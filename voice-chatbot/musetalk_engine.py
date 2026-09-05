"""
MuseTalk 엔진 - TTS 오디오를 받아 립싱크 비디오 프레임 생성
"""

import sys
import os
import copy
import glob
import io
import logging
import pickle
import random
import tempfile

import cv2
import numpy as np
import torch
from pydub import AudioSegment

MUSETALK_ROOT = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), 'MuseTalk')
sys.path.insert(0, MUSETALK_ROOT)

logger = logging.getLogger(__name__)


class MuseTalkEngine:
    def __init__(self, device: str = "cuda", fps: int = 25, batch_size: int = 8):
        self.device = device
        self.fps = fps
        self.batch_size = batch_size
        self.weight_dtype = torch.float16
        self.avatar = None
        self.stock_clips: list[list[bytes]] = []
        self._load_models()

    def _load_models(self):
        os.chdir(MUSETALK_ROOT)

        from musetalk.utils.utils import load_all_model
        from musetalk.utils.audio_processor import AudioProcessor
        from musetalk.utils.face_parsing import FaceParsing
        from transformers import WhisperModel

        logger.info("MuseTalk 모델 로딩 중...")

        self.vae, self.unet, self.pe = load_all_model(
            unet_model_path="./models/musetalkV15/unet.pth",
            vae_type="sd-vae",
            unet_config="./models/musetalkV15/musetalk.json",
            device=self.device,
        )
        self.pe = self.pe.half().to(self.device)
        self.vae.vae = self.vae.vae.half().to(self.device)
        self.unet.model = self.unet.model.half().to(self.device)

        self.timesteps = torch.tensor([0], device=self.device, dtype=torch.long)

        self.whisper = WhisperModel.from_pretrained("./models/whisper").to(
            self.device
        ).half()

        self.audio_processor = AudioProcessor(
            feature_extractor_path="./models/whisper"
        )

        self.fp = FaceParsing()

        logger.info("MuseTalk 모델 로딩 완료")

    def prepare_avatar(self, avatar_id: str, video_path: str, bbox_shift: int = 0):
        """아바타 전처리 (최초 1회, 이후 캐시 사용)"""
        os.chdir(MUSETALK_ROOT)

        from musetalk.utils.preprocessing import get_landmark_and_bbox, read_imgs
        from musetalk.utils.blending import get_image_prepare_material

        avatar_base = os.path.join(MUSETALK_ROOT, "results", "v15", "avatars", avatar_id)
        full_imgs_path = os.path.join(avatar_base, "full_imgs")
        mask_path = os.path.join(avatar_base, "mask")
        coords_path = os.path.join(avatar_base, "coords.pkl")
        latents_path = os.path.join(avatar_base, "latents.pt")
        mask_coords_path = os.path.join(avatar_base, "mask_coords.pkl")

        if os.path.exists(coords_path) and os.path.exists(latents_path):
            logger.info(f"아바타 캐시 로드: {avatar_id}")
            input_latent_list_cycle = torch.load(latents_path, weights_only=False)
            with open(coords_path, "rb") as f:
                coord_list_cycle = pickle.load(f)
            img_list = sorted(
                glob.glob(os.path.join(full_imgs_path, "*.[jpJP][pnPN]*[gG]")),
                key=lambda x: int(os.path.splitext(os.path.basename(x))[0]),
            )
            frame_list_cycle = read_imgs(img_list)
            with open(mask_coords_path, "rb") as f:
                mask_coords_list_cycle = pickle.load(f)
            mask_img_list = sorted(
                glob.glob(os.path.join(mask_path, "*.[jpJP][pnPN]*[gG]")),
                key=lambda x: int(os.path.splitext(os.path.basename(x))[0]),
            )
            mask_list_cycle = read_imgs(mask_img_list)
        else:
            logger.info(f"아바타 전처리 시작: {avatar_id}")
            os.makedirs(full_imgs_path, exist_ok=True)
            os.makedirs(mask_path, exist_ok=True)

            # 이미지 또는 비디오에서 프레임 추출
            ext = os.path.splitext(video_path)[1].lower()
            if ext in ('.jpg', '.jpeg', '.png', '.bmp'):
                # 이미지 한 장 → 단일 프레임으로 사용
                frame = cv2.imread(video_path)
                cv2.imwrite(f"{full_imgs_path}/00000000.png", frame)
            else:
                cap = cv2.VideoCapture(video_path)
                count = 0
                while True:
                    ret, frame = cap.read()
                    if not ret:
                        break
                    cv2.imwrite(f"{full_imgs_path}/{count:08d}.png", frame)
                    count += 1
                cap.release()

            img_list = sorted(glob.glob(os.path.join(full_imgs_path, "*.png")))
            coord_list, frame_list = get_landmark_and_bbox(img_list, bbox_shift)

            # VAE 인코딩
            input_latent_list = []
            coord_placeholder = (0.0, 0.0, 0.0, 0.0)
            for bbox, frame in zip(coord_list, frame_list):
                if bbox == coord_placeholder:
                    continue
                x1, y1, x2, y2 = bbox
                y2 = min(y2, frame.shape[0])
                crop = frame[y1:y2, x1:x2]
                resized = cv2.resize(crop, (256, 256), interpolation=cv2.INTER_LANCZOS4)
                latents = self.vae.get_latents_for_unet(resized)
                input_latent_list.append(latents)

            frame_list_cycle = frame_list + frame_list[::-1]
            coord_list_cycle = coord_list + coord_list[::-1]
            input_latent_list_cycle = input_latent_list + input_latent_list[::-1]
            mask_coords_list_cycle = []
            mask_list_cycle = []

            for i, frame in enumerate(frame_list_cycle):
                cv2.imwrite(f"{full_imgs_path}/{i:08d}.png", frame)
                x1, y1, x2, y2 = coord_list_cycle[i]
                mask, crop_box = get_image_prepare_material(
                    frame, [x1, y1, x2, y2], fp=self.fp, mode="jaw"
                )
                cv2.imwrite(f"{mask_path}/{i:08d}.png", mask)
                mask_coords_list_cycle.append(crop_box)
                mask_list_cycle.append(mask)

            with open(coords_path, "wb") as f:
                pickle.dump(coord_list_cycle, f)
            torch.save(input_latent_list_cycle, latents_path)
            with open(mask_coords_path, "wb") as f:
                pickle.dump(mask_coords_list_cycle, f)

        self.avatar = {
            "frame_list_cycle": frame_list_cycle,
            "coord_list_cycle": coord_list_cycle,
            "input_latent_list_cycle": input_latent_list_cycle,
            "mask_coords_list_cycle": mask_coords_list_cycle,
            "mask_list_cycle": mask_list_cycle,
        }
        logger.info(f"아바타 준비 완료: {avatar_id}, 사이클 프레임 수: {len(frame_list_cycle)}")

    @torch.no_grad()
    def audio_to_frames(self, mp3_bytes: bytes) -> tuple[list[bytes], float]:
        """
        MP3 바이트 → (JPEG 프레임 리스트, 오디오 길이(초))
        """
        os.chdir(MUSETALK_ROOT)

        from musetalk.utils.utils import datagen
        from musetalk.utils.blending import get_image_blending

        if self.avatar is None:
            raise RuntimeError("prepare_avatar()를 먼저 호출하세요.")

        # MP3 → WAV (16kHz mono)
        with tempfile.NamedTemporaryFile(suffix=".wav", delete=False) as f:
            wav_path = f.name
        try:
            audio = AudioSegment.from_mp3(io.BytesIO(mp3_bytes))
            audio = audio.set_frame_rate(16000).set_channels(1)
            audio.export(wav_path, format="wav")
            audio_duration = len(audio) / 1000.0

            # 오디오 특징 추출
            whisper_input_features, librosa_length = self.audio_processor.get_audio_feature(
                wav_path, weight_dtype=self.weight_dtype
            )
            whisper_chunks = self.audio_processor.get_whisper_chunk(
                whisper_input_features,
                self.device,
                self.weight_dtype,
                self.whisper,
                librosa_length,
                fps=self.fps,
                audio_padding_length_left=2,
                audio_padding_length_right=2,
            )
        finally:
            os.unlink(wav_path)

        # UNet 추론
        gen = datagen(
            whisper_chunks,
            self.avatar["input_latent_list_cycle"],
            self.batch_size,
        )
        res_frame_list = []
        for whisper_batch, latent_batch in gen:
            audio_feature_batch = self.pe(whisper_batch.to(self.device))
            latent_batch = latent_batch.to(device=self.device, dtype=self.unet.model.dtype)
            pred_latents = self.unet.model(
                latent_batch,
                self.timesteps,
                encoder_hidden_states=audio_feature_batch,
            ).sample
            pred_latents = pred_latents.to(device=self.device, dtype=self.vae.vae.dtype)
            recon = self.vae.decode_latents(pred_latents)
            res_frame_list.extend(recon)

        # 프레임 블렌딩 + JPEG 인코딩
        jpeg_frames = []
        for i, res_frame in enumerate(res_frame_list):
            cycle_idx = i % len(self.avatar["coord_list_cycle"])
            bbox = self.avatar["coord_list_cycle"][cycle_idx]
            ori_frame = copy.deepcopy(self.avatar["frame_list_cycle"][cycle_idx])
            x1, y1, x2, y2 = bbox
            try:
                res_frame = cv2.resize(res_frame.astype(np.uint8), (x2 - x1, y2 - y1))
            except Exception:
                continue
            mask = self.avatar["mask_list_cycle"][cycle_idx]
            mask_crop_box = self.avatar["mask_coords_list_cycle"][cycle_idx]
            combined = get_image_blending(ori_frame, res_frame, bbox, mask, mask_crop_box)

            _, buf = cv2.imencode(".jpg", combined, [cv2.IMWRITE_JPEG_QUALITY, 85])
            jpeg_frames.append(bytes(buf))

        return jpeg_frames, audio_duration

    def has_stock_talking_cache(self, avatar_id: str) -> bool:
        avatar_base = os.path.join(MUSETALK_ROOT, "results", "v15", "avatars", avatar_id)
        return os.path.exists(os.path.join(avatar_base, "stock_talking.pkl"))

    def prepare_stock_talking(self, avatar_id: str, phrase_mp3s: list[bytes]):
        """여러 문장으로 실제 립싱크를 한 번씩 돌려 '말하는' 스톡 클립을 만들고 캐싱한다.
        실시간 응답에서는 stock_frames_for_duration()으로 이 클립들을 재사용해
        매 응답마다의 GPU 추론을 건너뛴다 (최초 1회, 이후 캐시 사용)."""
        avatar_base = os.path.join(MUSETALK_ROOT, "results", "v15", "avatars", avatar_id)
        cache_path = os.path.join(avatar_base, "stock_talking.pkl")

        if os.path.exists(cache_path):
            with open(cache_path, "rb") as f:
                self.stock_clips = pickle.load(f)
            logger.info(f"스톡 토킹 클립 캐시 로드: {len(self.stock_clips)}개")
            return

        logger.info(f"스톡 토킹 클립 생성 시작: {len(phrase_mp3s)}개")
        self.stock_clips = []
        for mp3 in phrase_mp3s:
            frames, _ = self.audio_to_frames(mp3)
            if frames:
                self.stock_clips.append(frames)

        os.makedirs(avatar_base, exist_ok=True)
        with open(cache_path, "wb") as f:
            pickle.dump(self.stock_clips, f)
        logger.info(f"스톡 토킹 클립 생성 완료: {len(self.stock_clips)}개")

    def stock_frames_for_duration(self, duration_s: float) -> list[bytes]:
        """스톡 클립 하나를 무작위로 골라 필요한 길이만큼 왕복(ping-pong) 루프로
        늘리거나 잘라서 반환한다. GPU 추론 없이 즉시 반환된다."""
        if not self.stock_clips:
            raise RuntimeError("prepare_stock_talking()을 먼저 호출하세요.")

        clip = random.choice(self.stock_clips)
        n = len(clip)
        target = max(1, round(duration_s * self.fps))
        if n == 1:
            return [clip[0]] * target

        period = 2 * (n - 1)  # 앞→뒤→앞으로 왕복하는 한 주기 길이
        result = []
        for i in range(target):
            pos = i % period
            idx = pos if pos < n else period - pos
            result.append(clip[idx])
        return result
