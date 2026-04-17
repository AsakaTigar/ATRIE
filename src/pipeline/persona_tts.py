"""
PersonaTTS Main Pipeline

This module implements the end-to-end PersonaTTS pipeline that combines
Persona-LLM understanding, P2P Adapter, and TTS backbone.
"""

import torch
from dataclasses import dataclass
from typing import Optional, List, Union
from pathlib import Path
import yaml
import logging

# Local imports
import sys
sys.path.insert(0, str(Path(__file__).parent.parent.parent))

from src.persona_llm import PersonaLLM, PersonaConfig, EmotionOutput
from src.adapter import P2PAdapter, ProsodyFeatures

logger = logging.getLogger(__name__)


@dataclass
class TTSOutput:
    """TTS 输出结构"""
    audio: torch.Tensor       # (samples,) 音频波形
    sample_rate: int
    duration: float
    inference_time: float
    emotion_info: Optional[EmotionOutput] = None
    prosody_info: Optional[ProsodyFeatures] = None


class PersonaTTSPipeline:
    """
    PersonaTTS 端到端流水线
    
    整合 Persona-LLM + P2P Adapter + TTS Backbone
    """
    
    def __init__(
        self,
        config_path: Optional[str] = None,
        llm_model: str = "Qwen2.5-14B-Roleplay-ZH",
        tts_backend: str = "gpt_sovits_v4",
        adapter_path: Optional[str] = None,
        device: str = "cuda",
    ):
        """
        初始化 PersonaTTS 流水线
        
        Args:
            config_path: 配置文件路径
            llm_model: LLM 模型名称
            tts_backend: TTS 后端选择
            adapter_path: 预训练 Adapter 权重路径
            device: 运行设备
        """
        self.device = device
        self.tts_backend_name = tts_backend
        
        # 加载配置
        if config_path:
            with open(config_path, "r", encoding="utf-8") as f:
                self.config = yaml.safe_load(f)
        else:
            self.config = {}
        
        # 初始化各模块
        self.persona_llm = PersonaLLM(
            model_name=llm_model,
            device=device,
        )
        
        self.adapter = P2PAdapter(
            llm_dim=4096,  # Qwen2.5-14B hidden size
            tts_dim=256,
        ).to(device)
        
        # 加载 Adapter 权重 (如果有)
        if adapter_path and Path(adapter_path).exists():
            self.adapter.load_state_dict(torch.load(adapter_path, map_location=device))
            logger.info(f"Loaded adapter weights from {adapter_path}")
        
        # TTS 后端 (延迟初始化)
        self._tts_pipeline = None
        
        logger.info(f"PersonaTTS Pipeline initialized: LLM={llm_model}, TTS={tts_backend}")
    
    def set_character(self, persona_config: Union[PersonaConfig, str]) -> None:
        """
        设置角色配置
        
        Args:
            persona_config: PersonaConfig 对象或 YAML 文件路径
        """
        if isinstance(persona_config, str):
            persona_config = PersonaConfig.from_yaml(persona_config)
        
        self.persona_llm.set_persona(persona_config)
        self.current_persona = persona_config
        logger.info(f"Character set to: {persona_config.character_name}")
    
    def _init_tts_backend(self) -> None:
        """初始化 TTS 后端"""
        if self._tts_pipeline is not None:
            return
        
        logger.info(f"Initializing TTS backend: {self.tts_backend_name}")
        
        if self.tts_backend_name == "gpt_sovits_v4":
            # 动态导入 GPT-SoVITS
            gpt_sovits_path = Path(__file__).parent.parent.parent / "frameworks" / "GPT-SoVITS"
            sys.path.insert(0, str(gpt_sovits_path))
            
            from GPT_SoVITS.TTS_infer_pack.TTS import TTS, TTS_Config
            
            config_path = gpt_sovits_path / "GPT_SoVITS" / "configs" / "tts_infer.yaml"
            tts_config = TTS_Config(str(config_path))
            self._tts_pipeline = TTS(tts_config)
            
        else:
            raise ValueError(f"Unsupported TTS backend: {self.tts_backend_name}")
    
    def synthesize(
        self,
        text: str,
        reference_audio: Optional[str] = None,
        context: Optional[List[str]] = None,
        use_persona: bool = True,
        return_details: bool = False,
    ) -> TTSOutput:
        """
        端到端语音合成
        
        流程:
        1. LLM 推断情感状态
        2. Adapter 转换为韵律特征
        3. TTS 生成语音
        
        Args:
            text: 待合成文本
            reference_audio: 参考音频路径
            context: 对话上下文
            use_persona: 是否使用人格模块
            return_details: 是否返回详细信息
            
        Returns:
            TTSOutput: 合成结果
        """
        import time
        start_time = time.time()
        
        # Step 1: 情感推断
        emotion_output = None
        prosody_features = None
        
        if use_persona and hasattr(self, 'current_persona'):
            logger.debug(f"Inferring emotion for: {text[:50]}...")
            emotion_output = self.persona_llm.infer_emotion(text, context)
            logger.debug(f"Emotion: {emotion_output.emotion_category} (intensity: {emotion_output.emotion_intensity:.2f})")
            
            # Step 2: 韵律适配
            if emotion_output.embedding is not None:
                with torch.no_grad():
                    prosody_features = self.adapter(
                        emotion_output.embedding.unsqueeze(0).to(self.device),
                        seq_len=1,
                    )
        
        # Step 3: TTS 合成
        self._init_tts_backend()
        
        # 构建 TTS 请求
        tts_params = {
            "text": text,
            "text_lang": "ja" if hasattr(self, 'current_persona') else "auto",
            "ref_audio_path": reference_audio or self._get_default_reference(),
            "prompt_lang": "ja",
            "prompt_text": "",
            "top_k": 15,
            "top_p": 0.9,
            "temperature": 0.7,
        }
        
        # 应用韵律调整 (如果有)
        if prosody_features is not None and emotion_output is not None:
            # 根据情感调整参数
            emotion_config = self.current_persona.emotion_categories.get(
                emotion_output.emotion_category, {}
            )
            if emotion_config:
                tts_params["temperature"] = max(0.3, 0.7 * emotion_config.get("speed_scale", 1.0))
        
        # 调用 TTS
        audio_generator = self._tts_pipeline.run(tts_params)
        
        # 收集音频
        audio_chunks = []
        for sr, chunk in audio_generator:
            audio_chunks.append(torch.from_numpy(chunk))
        
        if audio_chunks:
            audio = torch.cat(audio_chunks)
        else:
            audio = torch.zeros(1)
            sr = 48000
        
        inference_time = time.time() - start_time
        
        return TTSOutput(
            audio=audio,
            sample_rate=sr,
            duration=len(audio) / sr,
            inference_time=inference_time,
            emotion_info=emotion_output if return_details else None,
            prosody_info=prosody_features if return_details else None,
        )
    
    def _get_default_reference(self) -> str:
        """获取默认参考音频"""
        if hasattr(self, 'current_persona') and "reference_audio" in self.config:
            return self.config["reference_audio"].get("neutral", "")
        return ""
    
    def batch_synthesize(
        self,
        texts: List[str],
        reference_audio: Optional[str] = None,
        show_progress: bool = True,
    ) -> List[TTSOutput]:
        """批量合成"""
        results = []
        
        iterator = texts
        if show_progress:
            from tqdm import tqdm
            iterator = tqdm(texts, desc="Synthesizing")
        
        for text in iterator:
            result = self.synthesize(text, reference_audio)
            results.append(result)
        
        return results


# Convenience function
def create_persona_tts(
    character_yaml: str,
    llm_model: str = "Qwen2.5-14B-Roleplay-ZH",
) -> PersonaTTSPipeline:
    """
    快速创建 PersonaTTS 实例
    
    Args:
        character_yaml: 角色配置 YAML 路径
        llm_model: LLM 模型名称
        
    Returns:
        PersonaTTSPipeline: 配置好的流水线
    """
    pipeline = PersonaTTSPipeline(llm_model=llm_model)
    pipeline.set_character(character_yaml)
    return pipeline


# Test
if __name__ == "__main__":
    import os
    # os.chdir removed for portability
    
    # 测试创建流水线
    print("Creating PersonaTTS pipeline...")
    # pipeline = create_persona_tts("configs/personas/atri.yaml")
    
    # 测试 PersonaConfig 加载
    config = PersonaConfig.from_yaml("configs/personas/atri.yaml")
    print(f"Loaded character: {config.character_name}")
    print(f"Catchphrases: {config.catchphrases[:2]}")
    print(f"Emotion categories: {list(config.emotion_categories.keys())}")
