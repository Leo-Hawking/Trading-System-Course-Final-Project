"""
Async FIX 4.2 client for Alpaca order routing.

Replaces REST-based order submission with low-latency FIX protocol.
Execution reports are pushed (no polling), giving faster fill confirmation
and eliminating the fill-polling state sync window.
"""
import asyncio
import ssl
import time
import logging
import uuid
from datetime import datetime, timezone
from typing import Optional, Callable, Awaitable

logger = logging.getLogger("fix_client")

SOH = '\x01'

# ─── FIX 4.2 Tags ───
TAG_BEGIN_STRING = 8
TAG_BODY_LENGTH = 9
TAG_MSG_TYPE = 35
TAG_SENDER_COMP_ID = 49
TAG_TARGET_COMP_ID = 56
TAG_MSG_SEQ_NUM = 34
TAG_SENDING_TIME = 52
TAG_CHECKSUM = 10
TAG_ENCRYPT_METHOD = 98
TAG_HEARTBT_INT = 108
TAG_RESET_SEQ_NUM = 141
TAG_PASSWORD = 554
TAG_CL_ORD_ID = 11
TAG_SYMBOL = 55
TAG_SIDE = 54
TAG_ORDER_QTY = 38
TAG_ORD_TYPE = 40
TAG_PRICE = 44
TAG_TIME_IN_FORCE = 59
TAG_TRANSACT_TIME = 60
TAG_EXEC_TYPE = 150
TAG_ORD_STATUS = 39
TAG_CUM_QTY = 14
TAG_AVG_PX = 6
TAG_ORDER_ID = 37
TAG_EXEC_ID = 17
TAG_TEXT = 58
TAG_ORIG_CL_ORD_ID = 41
TAG_TEST_REQ_ID = 112
TAG_LEAVES_QTY = 151

# OrdStatus / ExecType terminal states
_TERMINAL_ORD_STATUSES = frozenset({'2', '4', '8', 'C'})  # Filled, Canceled, Rejected, DoneForDay


def _fix_ts() -> str:
    """UTC timestamp in FIX format: YYYYMMDD-HH:MM:SS.sss"""
    return datetime.now(timezone.utc).strftime("%Y%m%d-%H:%M:%S.%f")[:-3]


def _build_fix_message(fields: list[tuple[int, str]],
                       sender: str, target: str, seq_num: int) -> bytes:
    """
    Build a complete FIX 4.2 message from a list of (tag, value) pairs.
    Tag 35 (MsgType) must be in fields. Header/trailer are added automatically.
    """
    # Extract MsgType
    msg_type = None
    body_fields = []
    for tag, val in fields:
        if tag == TAG_MSG_TYPE:
            msg_type = val
        else:
            body_fields.append((tag, val))
    if msg_type is None:
        raise ValueError("FIX message must include tag 35 (MsgType)")

    # Build body: header tags + user fields
    body_parts = [
        f"{TAG_MSG_TYPE}={msg_type}",
        f"{TAG_SENDER_COMP_ID}={sender}",
        f"{TAG_TARGET_COMP_ID}={target}",
        f"{TAG_MSG_SEQ_NUM}={seq_num}",
        f"{TAG_SENDING_TIME}={_fix_ts()}",
    ]
    for tag, val in body_fields:
        body_parts.append(f"{tag}={val}")

    body = SOH.join(body_parts) + SOH
    body_len = len(body.encode('ascii'))

    prefix = f"{TAG_BEGIN_STRING}=FIX.4.2{SOH}{TAG_BODY_LENGTH}={body_len}{SOH}"
    pre_checksum = prefix + body
    checksum = sum(pre_checksum.encode('ascii')) % 256

    full_msg = f"{pre_checksum}{TAG_CHECKSUM}={checksum:03d}{SOH}"
    return full_msg.encode('ascii')


def _parse_fix_messages(data: bytes) -> list[dict[int, str]]:
    """Parse raw bytes into list of {tag: value} dicts."""
    results = []
    text = data.decode('ascii', errors='replace')

    # Split on BeginString
    parts = text.split(f'{TAG_BEGIN_STRING}=FIX.4.2{SOH}')
    for part in parts:
        if not part.strip():
            continue
        msg = {}
        msg[TAG_BEGIN_STRING] = 'FIX.4.2'
        for field_str in part.split(SOH):
            if '=' not in field_str:
                continue
            tag_str, _, val = field_str.partition('=')
            try:
                msg[int(tag_str)] = val
            except ValueError:
                pass
        if TAG_MSG_TYPE in msg:
            results.append(msg)
    return results


class AlpacaFIXClient:
    """
    Async FIX 4.2 client for Alpaca order submission.

    Provides:
      - SSL/TLS connection with Logon/Logout lifecycle
      - NewOrderSingle submission with asyncio.Future-based fill tracking
      - OrderCancelRequest
      - Heartbeat keep-alive
      - Execution report parsing and callbacks
    """

    def __init__(
        self,
        host: str,
        port: int,
        sender_comp_id: str,
        target_comp_id: str,
        password: str,
        heartbeat_interval: int = 30,
    ):
        self.host = host
        self.port = port
        self.sender = sender_comp_id
        self.target = target_comp_id
        self.password = password
        self._heartbeat_interval = heartbeat_interval

        self._seq_num = 1
        self._reader: Optional[asyncio.StreamReader] = None
        self._writer: Optional[asyncio.StreamWriter] = None
        self._connected = False
        self._logon_confirmed = False
        self._logon_event = asyncio.Event()

        self._heartbeat_task: Optional[asyncio.Task] = None
        self._reader_task: Optional[asyncio.Task] = None

        # Order tracking: cl_ord_id → asyncio.Future[(filled_qty, avg_px)]
        self._pending_orders: dict[str, asyncio.Future] = {}
        self._buf = b""

    # ── Connection lifecycle ──────────────────

    async def connect(self):
        """Establish SSL connection and perform FIX Logon."""
        ctx = ssl.create_default_context()
        self._reader, self._writer = await asyncio.open_connection(
            self.host, self.port, ssl=ctx,
        )
        self._connected = True
        self._logon_event.clear()
        logger.info(f"FIX TCP connected to {self.host}:{self.port}")

        # Start background reader BEFORE sending Logon so we catch the response
        self._reader_task = asyncio.create_task(self._read_loop())

        # Logon message
        logon_fields = [
            (TAG_MSG_TYPE, 'A'),
            (TAG_ENCRYPT_METHOD, '0'),
            (TAG_HEARTBT_INT, str(self._heartbeat_interval)),
            (TAG_RESET_SEQ_NUM, 'Y'),
            (TAG_PASSWORD, self.password),
        ]
        await self._send(logon_fields)
        logger.info("FIX Logon sent")

        # Wait for Logon response (with timeout)
        try:
            await asyncio.wait_for(self._logon_event.wait(), timeout=10.0)
            logger.info("FIX Logon confirmed — session active")
        except asyncio.TimeoutError:
            logger.error("FIX Logon timeout — no response within 10s")
            await self.disconnect()
            raise ConnectionError("FIX Logon timeout")

        # Start heartbeat loop
        self._heartbeat_task = asyncio.create_task(self._heartbeat_loop())

    async def disconnect(self):
        """Send Logout and tear down connection."""
        if not self._connected:
            return
        self._connected = False

        try:
            await self._send([(TAG_MSG_TYPE, '5')])
            logger.info("FIX Logout sent")
        except Exception:
            pass

        if self._heartbeat_task:
            self._heartbeat_task.cancel()
        if self._reader_task:
            self._reader_task.cancel()
        if self._writer:
            self._writer.close()
            try:
                await self._writer.wait_closed()
            except Exception:
                pass

        # Fail any pending order futures
        for fut in self._pending_orders.values():
            if not fut.done():
                fut.set_result((0, 0.0))
        self._pending_orders.clear()
        logger.info("FIX session closed")

    @property
    def connected(self) -> bool:
        return self._connected and self._logon_confirmed

    # ── Order submission ──────────────────────

    async def submit_order(
        self,
        symbol: str,
        qty: int,
        side: str,
        order_type: str = "limit",
        limit_price: float = None,
        time_in_force: str = "ioc",
    ) -> tuple[str, asyncio.Future]:
        """
        Send NewOrderSingle. Returns (cl_ord_id, fill_future).
        fill_future resolves to (filled_qty, avg_price) on terminal state.
        """
        if not self.connected:
            raise ConnectionError("FIX session not active")

        cl_ord_id = uuid.uuid4().hex[:16]

        fix_side = '1' if side == 'buy' else '2'
        fix_ord_type = '2' if order_type == 'limit' else '1'
        tif_map = {"day": "0", "ioc": "3", "gtc": "1", "fok": "4"}
        fix_tif = tif_map.get(time_in_force, "3")

        fields = [
            (TAG_MSG_TYPE, 'D'),          # NewOrderSingle
            (TAG_CL_ORD_ID, cl_ord_id),
            (TAG_SYMBOL, symbol),
            (TAG_SIDE, fix_side),
            (TAG_ORDER_QTY, str(qty)),
            (TAG_ORD_TYPE, fix_ord_type),
            (TAG_TIME_IN_FORCE, fix_tif),
            (TAG_TRANSACT_TIME, _fix_ts()),
        ]
        if limit_price is not None and order_type == 'limit':
            fields.append((TAG_PRICE, f"{limit_price:.2f}"))

        # Prepare future before sending to avoid race
        loop = asyncio.get_running_loop()
        fill_future = loop.create_future()
        self._pending_orders[cl_ord_id] = fill_future

        await self._send(fields)
        logger.debug(f"FIX NewOrderSingle: {cl_ord_id} {side} {symbol} "
                      f"qty={qty} @ {limit_price}")

        return cl_ord_id, fill_future

    async def cancel_order(self, cl_ord_id: str, symbol: str,
                           side: str, qty: int):
        """Send OrderCancelRequest (tag 35=F)."""
        cancel_id = uuid.uuid4().hex[:16]
        fix_side = '1' if side == 'buy' else '2'
        fields = [
            (TAG_MSG_TYPE, 'F'),
            (TAG_CL_ORD_ID, cancel_id),
            (TAG_ORIG_CL_ORD_ID, cl_ord_id),
            (TAG_SYMBOL, symbol),
            (TAG_SIDE, fix_side),
            (TAG_ORDER_QTY, str(qty)),
            (TAG_TRANSACT_TIME, _fix_ts()),
        ]
        await self._send(fields)

    # ── Internal transport ────────────────────

    async def _send(self, fields: list[tuple[int, str]]):
        data = _build_fix_message(fields, self.sender, self.target, self._seq_num)
        self._seq_num += 1
        self._writer.write(data)
        await self._writer.drain()

    async def _read_loop(self):
        """Continuously read from socket and dispatch parsed messages."""
        while self._connected:
            try:
                chunk = await self._reader.read(8192)
                if not chunk:
                    logger.warning("FIX connection closed by remote")
                    self._connected = False
                    break
                self._buf += chunk
                self._process_buffer()
            except asyncio.CancelledError:
                break
            except Exception as e:
                logger.error(f"FIX read error: {e}")
                if self._connected:
                    await asyncio.sleep(0.1)

    def _process_buffer(self):
        """Extract complete FIX messages from the byte buffer."""
        # A complete message ends with 10=xxx\x01
        while True:
            # Find checksum tag
            idx = self._buf.find(b'10=')
            if idx == -1:
                break
            # Find SOH after checksum value (3 digits)
            end_search_start = idx + 3
            end_idx = self._buf.find(b'\x01', end_search_start)
            if end_idx == -1:
                break
            # Extract the complete message(s) up to this point
            raw = self._buf[:end_idx + 1]
            self._buf = self._buf[end_idx + 1:]

            try:
                for msg in _parse_fix_messages(raw):
                    self._on_message(msg)
            except Exception as e:
                logger.warning(f"FIX parse error: {e}")

    def _on_message(self, msg: dict[int, str]):
        """Route incoming FIX message by MsgType."""
        msg_type = msg.get(TAG_MSG_TYPE, '')

        if msg_type == 'A':       # Logon
            self._logon_confirmed = True
            self._logon_event.set()
        elif msg_type == '0':     # Heartbeat
            pass
        elif msg_type == '1':     # TestRequest
            test_id = msg.get(TAG_TEST_REQ_ID, '')
            hb_fields = [(TAG_MSG_TYPE, '0')]
            if test_id:
                hb_fields.append((TAG_TEST_REQ_ID, test_id))
            asyncio.ensure_future(self._send(hb_fields))
        elif msg_type == '8':     # ExecutionReport
            self._on_execution_report(msg)
        elif msg_type == '5':     # Logout
            logger.warning(f"FIX Logout received: {msg.get(TAG_TEXT, '')}")
            self._connected = False
            self._logon_confirmed = False
        elif msg_type == '3':     # Reject
            logger.error(f"FIX Session Reject: {msg.get(TAG_TEXT, '')}")
        elif msg_type == '9':     # OrderCancelReject
            logger.warning(f"FIX OrderCancelReject: {msg.get(TAG_TEXT, '')}")

    def _on_execution_report(self, msg: dict[int, str]):
        """Process ExecutionReport — resolve pending fill futures."""
        cl_ord_id = msg.get(TAG_CL_ORD_ID, '')
        exec_type = msg.get(TAG_EXEC_TYPE, '')
        ord_status = msg.get(TAG_ORD_STATUS, '')
        cum_qty = int(msg.get(TAG_CUM_QTY, '0') or '0')
        avg_px = float(msg.get(TAG_AVG_PX, '0') or '0')
        text = msg.get(TAG_TEXT, '')

        logger.info(f"FIX ExecReport: cl_ord_id={cl_ord_id} "
                     f"exec_type={exec_type} ord_status={ord_status} "
                     f"cum_qty={cum_qty} avg_px={avg_px:.4f}"
                     + (f" text={text}" if text else ""))

        if cl_ord_id and cl_ord_id in self._pending_orders:
            if ord_status in _TERMINAL_ORD_STATUSES:
                fut = self._pending_orders.pop(cl_ord_id)
                if not fut.done():
                    fut.set_result((cum_qty, avg_px))

    # ── Heartbeat ─────────────────────────────

    async def _heartbeat_loop(self):
        while self._connected:
            try:
                await asyncio.sleep(self._heartbeat_interval)
                if self._connected:
                    await self._send([(TAG_MSG_TYPE, '0')])
            except asyncio.CancelledError:
                break
            except Exception as e:
                logger.warning(f"FIX heartbeat error: {e}")
