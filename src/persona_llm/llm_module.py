"""
PersonaTTS: Character-Aware Speech Synthesis via LLM Persona Understanding

This module implements the Persona-LLM component that leverages 14B LLMs
to understand character personas and infer appropriate emotional states
for text-to-speech synthesis.
"""

import torch
from dataclasses import dataclass, field
from typing import Optional, List, Dict, Any
import yaml
from transformers import AutoTokenizer, AutoModelForCausalLM
import logging

logger = logging.getLogger(__name__)


@dataclass
class PersonaConfig:
    """角色人格配置"""
    character_name: str
    persona_description: str
    catchphrases: List[str] = field(default_factory=list)
    default_emotion: str = "neutral"
    language: str = "ja"
    emotion_categories: Dict[str, Dict] = field(default_factory=dict)
    
    @classmethod
    def from_yaml(cls, yaml_path: str) -> "PersonaConfig":
        """从 YAML 文件加载配置"""
        with open(yaml_path, "r", encoding="utf-8") as f:
            config = yaml.safe_load(f)
        return cls(
            character_name=config.get("character_name", "Unknown"),
            persona_description=config.get("persona_description", ""),
            catchphrases=config.get("catchphrases", []),
            default_emotion=config.get("default_emotion", "neutral"),
            language=config.get("language", "ja"),
            emotion_categories=config.get("emotion_categories", {}),
        )


@dataclass
class EmotionOutput:
    """情感推断输出"""
    emotion_category: str          # happy, sad, angry, etc.
    emotion_intensity: float       # 0.0 - 1.0
    valence: float                 # -1.0 - 1.0 (积极/消极)
    arousal: float                 # 0.0 - 1.0 (激活程度)
    dominance: float               # 0.0 - 1.0 (支配感)
    word_emphasis: List[bool]      # 词级重点标记
    reasoning: str                 # CoT 推理过程
    embedding: Optional[torch.Tensor] = None  # 情感嵌入 (4096,)
    
    def to_dict(self) -> Dict[str, Any]:
        return {
            "emotion_category": self.emotion_category,
            "emotion_intensity": self.emotion_intensity,
            "valence": self.valence,
            "arousal": self.arousal,
            "dominance": self.dominance,
            "word_emphasis": self.word_emphasis,
            "reasoning": self.reasoning,
        }


class PersonaLLM:
    """
    角色人格理解模块
    
    利用 14B LLM 理解角色人格并推断输入文本的情感状态
    """
    
    SYSTEM_PROMPT_TEMPLATE = """你是一个专业的情感分析助手,专门分析动漫角色的对话情感。

【角色信息】
角色名称: {character_name}
角色描述: {persona_description}
角色口癖: {catchphrases}

【任务】
分析以下对话文本,推断角色在说这句话时的情感状态。

请输出 JSON 格式:
{{
    "emotion": "<情感类别: happy/sad/angry/excited/tsundere/confused/neutral/robotic>",
    "intensity": <0.0-1.0 情感强度>,
    "valence": <-1.0到1.0 积极/消极程度>,
    "arousal": <0.0-1.0 激活/平静程度>,
    "dominance": <0.0-1.0 支配/顺从程度>,
    "reasoning": "<简短说明为什么是这个情感>"
}}"""

    def __init__(
        self,
        model_name: str = "Qwen2.5-14B-Roleplay-ZH",
        model_path: Optional[str] = None,
        device: str = "cuda",
        torch_dtype: torch.dtype = torch.float16,
    ):
        """
        初始化 Persona-LLM 模块
        
        Args:
            model_name: 模型名称
            model_path: 模型路径 (如果为 None 则从 HuggingFace 加载)
            device: 运行设备
            torch_dtype: 模型精度
        """
        self.model_name = model_name
        self.device = device
        self.torch_dtype = torch_dtype
        self.persona_config: Optional[PersonaConfig] = None
        
        # 模型路径
        if model_path is None:
            model_path = f"weights/llm/{model_name}"
        self.model_path = model_path
        
        # 延迟加载模型
        self._model = None
        self._tokenizer = None
        
        logger.info(f"PersonaLLM initialized with model: {model_name}")
    
    def load_model(self) -> None:
        """加载 LLM 模型"""
        if self._model is not None:
            return
            
        logger.info(f"Loading model from {self.model_path}...")
        
        self._tokenizer = AutoTokenizer.from_pretrained(
            self.model_path,
            trust_remote_code=True,
        )
        
        self._model = AutoModelForCausalLM.from_pretrained(
            self.model_path,
            torch_dtype=self.torch_dtype,
            device_map="auto",
            trust_remote_code=True,
        )
        
        self._model.eval()
        logger.info("Model loaded successfully")
    
    def set_persona(self, config: PersonaConfig) -> None:
        """设置角色人格配置"""
        self.persona_config = config
        logger.info(f"Persona set to: {config.character_name}")
    
    def _build_system_prompt(self) -> str:
        """构建 System Prompt"""
        if self.persona_config is None:
            raise ValueError("Persona config not set. Call set_persona() first.")
        
        return self.SYSTEM_PROMPT_TEMPLATE.format(
            character_name=self.persona_config.character_name,
            persona_description=self.persona_config.persona_description,
            catchphrases=", ".join(self.persona_config.catchphrases),
        )
    
    def infer_emotion(
        self,
        text: str,
        context: Optional[List[str]] = None,
        use_cot: bool = True,
    ) -> EmotionOutput:
        """
        推断文本的情感状态
        
        Args:
            text: 待合成的文本
            context: 对话历史上下文 (可选)
            use_cot: 是否使用 Chain-of-Thought 推理
            
        Returns:
            EmotionOutput: 情感推断结果
        """
        self.load_model()
        
        # 构建消息
        messages = [
            {"role": "system", "content": self._build_system_prompt()},
        ]
        
        # 添加上下文
        if context:
            for ctx in context[-3:]:  # 最多使用最近3轮上下文
                messages.append({"role": "user", "content": ctx})
        
        # 添加当前文本
        user_message = f"分析这句话的情感:\n「{text}」"
        if use_cot:
            user_message += "\n\n请先分析角色说这句话的场景和心理状态，然后给出情感判断。"
        messages.append({"role": "user", "content": user_message})
        
        # 生成
        input_text = self._tokenizer.apply_chat_template(
            messages,
            tokenize=False,
            add_generation_prompt=True,
        )
        
        inputs = self._tokenizer(input_text, return_tensors="pt").to(self.device)
        
        with torch.no_grad():
            outputs = self._model.generate(
                **inputs,
                max_new_tokens=256,
                temperature=0.7,
                top_p=0.9,
                do_sample=True,
                output_hidden_states=True,
                return_dict_in_generate=True,
            )
        
        # 解析输出
        generated_text = self._tokenizer.decode(
            outputs.sequences[0][inputs.input_ids.shape[1]:],
            skip_special_tokens=True,
        )
        
        # 提取情感嵌入 (使用最后一层的 pooled hiddenstate)
        # 这里使用简化版本，实际实现需要更精细的处理
        embedding = None
        if hasattr(outputs, "hidden_states") and outputs.hidden_states:
            last_hidden = outputs.hidden_states[-1][-1]  # 最后一个 token 的隐藏状态
            embedding = last_hidden.mean(dim=0)  # (hidden_dim,)
        
        # 解析 JSON 响应
        emotion_result = self._parse_emotion_response(generated_text)
        emotion_result["embedding"] = embedding
        
        return EmotionOutput(**emotion_result)
    
    def _parse_emotion_response(self, response: str) -> Dict[str, Any]:
        """解析 LLM 的情感响应"""
        import json
        import re
        
        # 尝试提取 JSON
        json_match = re.search(r'\{[^{}]*\}', response, re.DOTALL)
        
        default_result = {
            "emotion_category": "neutral",
            "emotion_intensity": 0.5,
            "valence": 0.0,
            "arousal": 0.4,
            "dominance": 0.5,
            "word_emphasis": [],
            "reasoning": response,
        }
        
        if json_match:
            try:
                parsed = json.loads(json_match.group())
                return {
                    "emotion_category": parsed.get("emotion", "neutral"),
                    "emotion_intensity": float(parsed.get("intensity", 0.5)),
                    "valence": float(parsed.get("valence", 0.0)),
                    "arousal": float(parsed.get("arousal", 0.4)),
                    "dominance": float(parsed.get("dominance", 0.5)),
                    "word_emphasis": parsed.get("word_emphasis", []),
                    "reasoning": parsed.get("reasoning", response),
                }
            except (json.JSONDecodeError, ValueError, KeyError):
                pass
        
        return default_result
    
    def get_emotion_embedding(self, text: str) -> torch.Tensor:
        """
        提取情感嵌入向量
        
        Args:
            text: 输入文本
            
        Returns:
            torch.Tensor: 情感嵌入 (4096,)
        """
        result = self.infer_emotion(text, use_cot=False)
        if result.embedding is not None:
            return result.embedding
        else:
            raise RuntimeError("Failed to extract emotion embedding")
    
    def batch_infer(
        self,
        texts: List[str],
        show_progress: bool = True,
    ) -> List[EmotionOutput]:
        """
        批量情感推断
        
        Args:
            texts: 文本列表
            show_progress: 是否显示进度
            
        Returns:
            List[EmotionOutput]: 情感结果列表
        """
        results = []
        
        iterator = texts
        if show_progress:
            from tqdm import tqdm
            iterator = tqdm(texts, desc="Inferring emotions")
        
        for text in iterator:
            result = self.infer_emotion(text)
            results.append(result)
        
        return results


# Test
if __name__ == "__main__":
    # 测试代码
    persona = PersonaConfig.from_yaml("configs/personas/atri.yaml")
    print(f"Loaded persona: {persona.character_name}")
    print(f"Catchphrases: {persona.catchphrases}")
