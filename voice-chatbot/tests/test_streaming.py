"""Protocol tests with fake models; no GPU or API calls required."""
import ast
import asyncio
import io
import json
import logging
import threading
import time
import unittest
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from types import SimpleNamespace


class FakeAudio:
    """AudioSegment.from_mp3() stand-in: only len() is used by main.py."""
    def __len__(self):
        return 1000  # ms


class FakeAudioSegment:
    @staticmethod
    def from_mp3(buf):
        return FakeAudio()


class StreamingTests(unittest.IsolatedAsyncioTestCase):
    async def run_case(self, mode='normal'):
        first_sent = threading.Event()
        class LLM:
            def __init__(self, **kwargs): pass
            def stream(self, text, context=None):
                if mode == 'empty': return
                yield '첫 문장.'
                # The first segment must be delivered before the LLM finishes
                # (voice path only; text_query has no segment to wait for).
                if mode != 'text_query' and not first_sent.wait(2):
                    raise RuntimeError('first segment blocked on full response')
                if mode == 'error': raise ValueError('model failure')
                yield '다음 문장.'
        class Socket:
            def __init__(self): self.events = []; self.received = False
            async def accept(self): pass
            async def receive(self):
                if self.received: return {'type': 'websocket.disconnect'}
                self.received = True
                if mode == 'text_query':
                    return {'text': json.dumps({'type': 'text_query', 'text': '질문'})}
                return {'bytes': b'audio'}
            async def send_json(self, msg):
                self.events.append(msg)
                if msg['type'] == 'segment_done': first_sent.set()
            async def send_bytes(self, data): self.events.append(data)
        tree = ast.parse((Path(__file__).parents[1] / 'main.py').read_text())
        endpoint = next(n for n in tree.body if isinstance(n, ast.AsyncFunctionDef) and n.name == 'websocket_endpoint')
        endpoint.decorator_list = []
        with ThreadPoolExecutor(max_workers=2) as executor:
            scope = dict(asyncio=asyncio, json=json, time=time, io=io, logger=logging.getLogger('test'),
                         WebSocket=Socket, WebSocketDisconnect=ConnectionError,
                         LLMEngine=LLM, OPENAI_API_KEY='',
                         gpu_executor=executor, llm_executor=executor,
                         AudioSegment=FakeAudioSegment,
                         stt_engine=SimpleNamespace(transcribe=lambda *a, **k: '' if mode == 'silence' else '질문'),
                         build_context=lambda text, lang, current_guest: (None, current_guest),
                         tts_engine=SimpleNamespace(synthesize=lambda text: text.encode()),
                         musetalk_engine=SimpleNamespace(
                             fps=25,
                             stock_frames_for_duration=lambda duration_s: [b'jpeg'],
                         ))
            exec(compile(ast.Module(body=[endpoint], type_ignores=[]), 'main.py', 'exec'), scope)
            ws = Socket()
            await asyncio.wait_for(scope['websocket_endpoint'](ws), 5)
        return ws.events

    async def test_first_segment_does_not_wait_for_full_llm(self):
        events = await self.run_case()
        responses = [e for e in events if isinstance(e, dict) and e['type'] == 'response']
        self.assertEqual([e['text'] for e in responses], ['첫 문장.', '다음 문장.'])
        for response in responses:
            i = events.index(response)
            self.assertEqual(events[i + 1], b'\x02jpeg')
            self.assertTrue(events[i + 2].startswith(b'\x01'))
            self.assertEqual(events[i + 3]['type'], 'segment_done')
        self.assertEqual(events[-1]['type'], 'done')

    async def test_stream_error_is_reported(self):
        events = await self.run_case('error')
        self.assertEqual(events[-1]['type'], 'error')

    async def test_empty_response_completes(self):
        self.assertEqual((await self.run_case('empty'))[-1]['type'], 'done')

    async def test_silence(self):
        self.assertEqual((await self.run_case('silence'))[-1]['msg'], 'no_speech')

    async def test_text_query_answers_without_audio_or_video(self):
        """타이핑 질문: STT/TTS/립싱크 없이 텍스트로만, 한 번에 답한다."""
        events = await self.run_case('text_query')
        responses = [e for e in events if isinstance(e, dict) and e['type'] == 'response']
        self.assertEqual(len(responses), 1)
        self.assertEqual(responses[0]['text'], '첫 문장. 다음 문장.')
        self.assertNotIn('fps', responses[0])
        self.assertFalse(any(isinstance(e, bytes) for e in events))
        self.assertEqual(events[-1]['type'], 'done')

if __name__ == '__main__':
    unittest.main()
