"""Bound request bytes even when clients omit Content-Length; compress JSON replies."""
import gzip

from starlette.responses import JSONResponse


class JsonGzipMiddleware:
    """Gzip complete JSON replies for clients that accept it.

    Image records, queue pages and catalogs are JSON that compresses several
    times over a slow link. Media, streams and already-encoded replies pass
    through untouched (image prefetch relies on their exact Content-Length).
    Replies that carry the session's CSRF proof are never compressed, so its
    length cannot leak through compression (BREACH); HTML pages are not
    compressed for the same reason.
    """

    SECRET_PATHS = frozenset({'/api/hosted/session', '/api/hosted/login'})

    def __init__(self, app, minimum_size=1024, level=5, prefixes=('/api/hosted/',)):
        self.app, self.minimum_size, self.level, self.prefixes = app, minimum_size, level, tuple(prefixes)

    async def __call__(self, scope, receive, send):
        path = scope.get('path', '')
        if scope['type'] != 'http' or not path.startswith(self.prefixes) or path in self.SECRET_PATHS:
            return await self.app(scope, receive, send)
        accepted = dict(scope.get('headers', [])).get(b'accept-encoding', b'').lower()
        if b'gzip' not in accepted:
            return await self.app(scope, receive, send)
        held = None
        passthrough = False

        async def compressing_send(message):
            nonlocal held, passthrough
            if passthrough:
                return await send(message)
            if message['type'] == 'http.response.start':
                headers = {key.lower(): value for key, value in message.get('headers', [])}
                if headers.get(b'content-type', b'').startswith(b'application/json') and b'content-encoding' not in headers:
                    held = message
                    return
                passthrough = True
                return await send(message)
            if message['type'] == 'http.response.body' and held is not None:
                start, held = held, None
                passthrough = True
                body = message.get('body', b'')
                if message.get('more_body', False) or len(body) < self.minimum_size:
                    await send(start)
                    return await send(message)
                compressed = gzip.compress(body, compresslevel=self.level, mtime=0)
                headers = [(key, value) for key, value in start.get('headers', []) if key.lower() not in (b'content-length', b'vary')]
                vary = [value for key, value in start.get('headers', []) if key.lower() == b'vary']
                headers += [(b'content-encoding', b'gzip'), (b'content-length', str(len(compressed)).encode()),
                            (b'vary', (vary[0] + b', Accept-Encoding') if vary else b'Accept-Encoding')]
                await send({**start, 'headers': headers})
                return await send({**message, 'body': compressed})
            return await send(message)

        await self.app(scope, receive, compressing_send)


class RequestBodyTooLarge(Exception):
    pass


class BodyLimitMiddleware:
    def __init__(self, app, json_limit=17 * 1024 * 1024, upload_limit=260 * 1024 * 1024, large_prefixes=(), large_limit=None):
        self.app, self.json_limit, self.upload_limit = app, json_limit, upload_limit
        # Streamed pass-through paths (the admin workbench) carry dataset and
        # model uploads; they are never parsed or buffered by this process.
        self.large_prefixes, self.large_limit = tuple(large_prefixes), large_limit

    async def __call__(self, scope, receive, send):
        if scope['type'] != 'http':
            return await self.app(scope, receive, send)
        headers = dict(scope.get('headers', []))
        upload = headers.get(b'content-type', b'').lower().startswith(b'multipart/form-data')
        limit = self.upload_limit if upload else self.json_limit
        if self.large_limit and scope.get('path', '').startswith(self.large_prefixes):
            limit = self.large_limit
        try:
            declared = int(headers.get(b'content-length', b'0'))
        except ValueError:
            return await JSONResponse({'error': 'invalid_content_length'}, 400)(scope, receive, send)
        if declared < 0 or declared > limit:
            return await JSONResponse({'error': 'request_too_large'}, 413)(scope, receive, send)
        consumed, rejected, started = 0, False, False

        async def bounded_receive():
            nonlocal consumed, rejected
            message = await receive()
            if message['type'] == 'http.request':
                consumed += len(message.get('body', b''))
                if consumed > limit:
                    rejected = True
                    raise RequestBodyTooLarge()
            return message

        async def bounded_send(message):
            nonlocal started
            if rejected:
                # Parsers sometimes convert receive exceptions into a generic
                # malformed-body response. Preserve the actual size-limit cause.
                return
            if message['type'] == 'http.response.start':
                started = True
            await send(message)
        try:
            await self.app(scope, bounded_receive, bounded_send)
        except Exception:
            if not rejected:
                raise
        if rejected and not started:
            await JSONResponse({'error': 'request_too_large'}, 413)(scope, receive, send)
