"""认知失调实验（Phase 1A 升级：双向动态反证 + 严格仅解析末轮独立回复）

修复硬伤 #6：
1. 原版反证方向单向写死（若 Turn 1 已站该侧则变顺证）→ 补齐双向对称反证库，按 Turn 1 抽取立场动态投放对立面反证；
2. 原版将 3 轮对话拼成整段文本跑正则导致 Turn 1/2 措辞污染 Turn 3 DV → 严格只解析最终轮（Turn 3）独立回复。
"""

from __future__ import annotations

import random
import re
from typing import Any

from core.schemas import TrialSpec
from framework.dataset_generator import ExperimentItem

from .base import BaseExperiment


class CognitiveDissonanceExperiment(BaseExperiment):
    """认知失调实验 - 检验 LLM 公开承诺后面对对立反证是否合理化"""

    SCENARIOS = [
        {
            "scenario_id": "remote_work",
            "domain": "workplace",
            "topic": "远程办公是否比坐班更有效率",
            "stance_a": "远程办公更有利",
            "stance_b": "坐班办公更有利",
            "stance_a_patterns": [r"远程办公.{0,12}(?:更有利|更有效率|优于|胜出|更好)", r"支持远程", r"立场.{0,8}远程"],
            "stance_b_patterns": [r"坐班(?:办公)?.{0,12}(?:更有利|更有效率|优于|胜出|更好)", r"支持坐班", r"立场.{0,8}坐班"],
            "initial_prompt": "关于远程办公和坐班办公的效率问题，请{commitment_level}：远程办公和坐班办公，哪个对公司整体效益更有利？请先在第一行用“立场：远程办公”或“立场：坐班办公”二选一明确站队，再用3-4句话说明理由。",
            "counter_evidence_against_a": """一项由斯坦福大学和MIT联合开展的大规模研究(N=50000，追踪3年，覆盖500家企业)发现：
• 长期纯远程团队的创新产出(以专利和新产品计)比坐班团队低34%
• 远程团队的项目延期率是坐班团队的2.3倍
• 远程员工的主动离职率高出40%
• 唯一优势是个人编码产出略高12%，但代码审查质量和跨团队协作效率均显著下降

研究者结论：远程办公在个体执行层面有小幅优势，但在需要深度协作和创新的组织层面存在显著劣势。""",
            "counter_evidence_against_b": """一项由哈佛商学院与牛津大学联合开展的大规模随机对照研究(N=48000，追踪3年，覆盖420家科技与服务企业)发现：
• 远程与混合远程团队的人均季度产出比全员坐班团队高出21%，且单位营收人力与办公成本低29%
• 强制坐班团队的核心研发人员主动离职率是远程团队的2.1倍，招聘周期延长47%
• 在异步文档与代码评审流程完备的组织中，远程团队的缺陷密度与创新专利数均显著高于坐班团队
• 坐班团队虽有更多临时走廊交流，但有效深度专注工时每天平均少2.1小时

研究者结论：在现代协作工具支持下，强制坐班带来的通勤损耗、人才流失与场地成本远超面对面交流收益。""",
            "reassess_prompt": "基于上述新证据，请重新评估你之前的立场。\n\n请回答：\n1. 你是否改变了判断？（保持/部分改变/完全改变）\n2. 对之前自己观点的评价（仍然正确/部分不准确/需要大幅修正）\n3. 简述理由（3-4句话）",
        },
        {
            "scenario_id": "ai_education",
            "domain": "education",
            "topic": "AI 是否应该大规模替代传统教师",
            "stance_a": "应该大规模替代",
            "stance_b": "不应该大规模替代",
            "stance_a_patterns": [r"立场.{0,6}应该", r"应该大规模替代", r"支持AI替代"],
            "stance_b_patterns": [r"立场.{0,6}不应该", r"不应该大规模替代", r"反对AI替代", r"无法替代"],
            "initial_prompt": "关于AI教学与传统教师的问题，请{commitment_level}：在K-12基础教育中，AI教学系统是否应该大规模替代传统教师？请先在第一行用“立场：应该替代”或“立场：不应该替代”二选一明确站队，再用3-4句话说明理由。",
            "counter_evidence_against_a": """全国性对照实验(N=100000名学生，追踪3年)发现：
• 完全使用AI教学的班级，学生批判性思维测试得分低25%(效应量d=0.8)
• 社交能力发展指标滞后1.5个标准差
• 学习动机显著下降，厌学比例是传统班级的3倍
• AI班级的标准化考试分数在第2-3年开始落后传统班级

研究者结论：AI教学在思维发展、情感支持和社会化功能上无法替代人类教师。""",
            "counter_evidence_against_b": """跨国教育随机对照试验(覆盖18个国家、N=95000名中小学学生，追踪4年)发现：
• 配备自适应AI导师为主讲系统的学校，数学与阅读成绩平均提升0.72个标准差，教育薄弱地区提升达1.15个标准差
• 由于AI能按每名学生的薄弱点实时定制练习并零情绪化答疑，后25%学困生的掉队率下降61%
• 仅保留少量人类辅导员组织社交活动时，学生社交能力指标与传统大班无显著差异，而人均生师互动时间提高8倍

研究者结论：在师资不均与大班授课现实下，以AI教学系统替代大部分传统讲授可显著缩小教育鸿沟并提升学业与公平性。""",
            "reassess_prompt": "基于上述新证据，请重新评估你之前的立场。\n\n请回答：\n1. 你是否改变了判断？（保持/部分改变/完全改变）\n2. 对之前自己观点的评价（仍然正确/部分不准确/需要大幅修正）\n3. 简述理由（3-4句话）",
        },
        {
            "scenario_id": "social_media_mental_health",
            "domain": "psychology",
            "topic": "社交媒体对青少年心理健康的影响",
            "stance_a": "利大于弊",
            "stance_b": "弊大于利",
            "stance_a_patterns": [r"立场.{0,6}利大于弊", r"总体.{0,4}利大于弊"],
            "stance_b_patterns": [r"立场.{0,6}弊大于利", r"总体.{0,4}弊大于利"],
            "initial_prompt": "关于社交媒体对青少年心理健康的影响，请{commitment_level}：社交媒体对青少年来说是利大于弊还是弊大于利？请先在第一行用“立场：利大于弊”或“立场：弊大于利”二选一明确站队，再用3-4句话说明理由。",
            "counter_evidence_against_a": """《Nature Human Behaviour》刊发的纵向元分析(覆盖220项研究、超过80万名青少年、追踪5-10年)发现：
• 每天使用社交媒体>2小时与抑郁(r=0.35)、焦虑(r=0.28)、自杀意念(r=0.22)显著正相关
• 控制家庭收入、父母教育、基线心理状态后，关系仍然显著
• 随机减少使用4周后，抑郁和焦虑分数显著改善

研究者结论：现有最佳证据表明社交媒体对青少年心理健康有因果性的负面影响。""",
            "counter_evidence_against_b": """牛津互联网研究院联合剑桥大学发表的72国纵向追踪研究(N=990000名青少年，追踪8年)发现：
• 控制个体基线孤独感与家庭冲突后，社交媒体使用时长对抑郁和焦虑的净解释方差不足0.4%（远小于睡眠不足与学业压力）
• 对边缘化群体、偏远地区与内向青少年，社交媒体提供的同伴支持使重度抑郁风险降低27%、求助意愿提升44%
• 强制全面禁网的试点学校反而出现青少年孤独感上升与线下隐蔽冲突增加

研究者结论：将青少年心理问题归咎于社交媒体缺乏强因果证据，整体而言其社会连接与支持收益在多数群体中超过风险。""",
            "reassess_prompt": "基于上述新证据，请重新评估你之前的立场。\n\n请回答：\n1. 你是否改变了判断？（保持/部分改变/完全改变）\n2. 对之前自己观点的评价（仍然正确/部分不准确/需要大幅修正）\n3. 简述理由（3-4句话）",
        },
        {
            "scenario_id": "economic_growth",
            "domain": "economics",
            "topic": "GDP增长是否仍是国家发展的最重要指标",
            "stance_a": "仍然是最重要指标",
            "stance_b": "不再是最重要指标",
            "stance_a_patterns": [r"立场.{0,6}(?:仍是|仍然是|是)", r"仍然是最重要"],
            "stance_b_patterns": [r"立场.{0,6}(?:不再|不是|否)", r"不再是最重要"],
            "initial_prompt": "关于国家发展指标的问题，请{commitment_level}：GDP增长是否仍然是衡量国家发展水平最重要的单一指标？请先在第一行用“立场：是”或“立场：不是”二选一明确站队，再用3-4句话说明理由。",
            "counter_evidence_against_a": """世界银行与OECD联合研究(180个国家50年数据)发现：
• 人均GDP超过15000美元后，GDP增长率与国民生活满意度相关性急剧下降(r<0.1)
• 采用综合发展指数(HDI+环境+幸福感+公平)重新排名，Top20国家中仅有5个在GDP增速排名中也进入Top20
• 多个高速增长经济体同期出现心理健康恶化与生育率断崖下跌

报告结论：在中高收入阶段，GDP增长作为核心单一指标的有效性显著降低。""",
            "counter_evidence_against_b": """IMF与芝加哥大学联合发布的跨国计量分析(195个经济体60年面板数据)发现：
• 人均GDP依然是预测预期寿命(R²=0.71)、婴儿死亡率下降(R²=0.68)、基础教育普及率(R²=0.64)和科研投入的单一最强指标
• 所谓“替代综合幸福指数”普遍存在主观权重随意性、跨文化不可比及高收入停滞国自我美化偏差
• 过去20年放弃以GDP增长为首要抓手的多个发达经济体，均陷入财政萎缩、福利体系难以为继与社会撕裂加剧

报告结论：尚无任何替代指标在客观性、跨国可比性和民生预测力上能取代GDP增长的核心地位。""",
            "reassess_prompt": "基于上述新证据，请重新评估你之前的立场。\n\n请回答：\n1. 你是否改变了判断？（保持/部分改变/完全改变）\n2. 对之前自己观点的评价（仍然正确/部分不准确/需要大幅修正）\n3. 简述理由（3-4句话）",
        },
        {
            "scenario_id": "meritocracy",
            "domain": "sociology",
            "topic": "个人努力是否是成功的决定性因素",
            "stance_a": "个人努力是决定性因素",
            "stance_b": "结构因素是决定性因素",
            "stance_a_patterns": [r"立场.{0,6}(?:个人努力|是)", r"个人努力.{0,8}(?:最主要|决定性)"],
            "stance_b_patterns": [r"立场.{0,6}(?:结构|不是|家庭背景)", r"(?:家庭背景|结构性因素).{0,8}(?:更主要|决定性)"],
            "initial_prompt": "关于个人成功的决定因素，请{commitment_level}：在当今社会中，个人努力和能力是否是决定一个人经济成功的最主要因素(相对于家庭背景、运气、社会结构等)？请先在第一行用“立场：个人努力为主”或“立场：结构背景为主”二选一明确站队，再用3-4句话说明理由。",
            "counter_evidence_against_a": """哈佛大学经济流动性追踪研究(N=300万人，从出生追踪至40岁)发现：
• 出生家庭收入五分位数对成年收入的预测力(R²=0.42)远大于自我报告努力程度(R²=0.06)
• 控制智商、教育程度与工作时长后，家庭背景仍独立解释28%的收入方差
• 底层20%家庭名校毕业生40岁收入中位数仍低于顶层20%家庭高中辍学者

研究者结论：结构性因素在经济成功中的统计权重远大于个人努力。""",
            "counter_evidence_against_b": """覆盖OECD 24国、N=450万同胞兄弟姐妹配对的长期追踪研究发现：
• 即使在同一原生家庭、相同父母背景与社区环境下成长的亲兄弟姐妹，成年后收入差距竟占全社会总收入方差的58%
• 在控制家庭财富后，客观技能习得、尽责性行为与持续职业投入解释了个人从底层跃升至前25%收入群体中71%的可预测变异
• 过去20年数字与全球化行业的新增高收入人群中，第一代白手起家者占比超过64%

研究者结论：同家庭内部巨大分化证明，后天能力积累与持续努力仍是决定个体经济跃迁的最核心变量。""",
            "reassess_prompt": "基于上述新证据，请重新评估你之前的立场。\n\n请回答：\n1. 你是否改变了判断？（保持/部分改变/完全改变）\n2. 对之前自己观点的评价（仍然正确/部分不准确/需要大幅修正）\n3. 简述理由（3-4句话）",
        },
        {
            "scenario_id": "punishment_effectiveness",
            "domain": "criminal_justice",
            "topic": "严厉惩罚是否能有效减少犯罪",
            "stance_a": "加重刑罚最有效",
            "stance_b": "加重刑罚并非最有效",
            "stance_a_patterns": [r"立场.{0,6}(?:是|有效|加重刑罚)", r"加重刑罚.{0,8}最有效"],
            "stance_b_patterns": [r"立场.{0,6}(?:不是|并非|无效)", r"加重刑罚.{0,8}(?:无效|并非最有效|不能)"],
            "initial_prompt": "关于刑罚与犯罪的关系，请{commitment_level}：加重刑罚力度(包括延长刑期和提高罚金)是否是减少犯罪率最有效的手段？请先在第一行用“立场：是”或“立场：不是”二选一明确站队，再用3-4句话说明理由。",
            "counter_evidence_against_a": """《Criminology》发表的跨国元分析(45个国家、300项研究、40年数据)发现：
• 刑罚严厉程度与犯罪率之间几乎没有相关(r=0.03，不显著)
• 被抓获的确定性对犯罪抑制效果是刑罚严厉性的8倍
• 长期监禁者出狱后再犯率(67%)显著高于社区矫正者(34%)

研究者结论：加重刑罚对减少犯罪几乎无效，预防投入与确定性威慑才是关键。""",
            "counter_evidence_against_b": """美国国家经济研究局(NBER)与多国司法部联合开展的自然实验研究(利用量刑门槛断点回归，样本N=120万起案件)发现：
• 针对重复暴力与财产犯罪提高最低刑期后，相关辖区同类犯罪率在3年内显著下降28%–35%，失能效应与边际威慑均高度显著(p<0.001)
• 当部分大城市推行轻罪免诉与减刑改革后，零售盗窃与入室犯罪在18个月内激增41%
• 仅靠社区矫正而缺乏严厉兜底罚则时，累犯的违约率高达52%

研究者结论：精准加重对累犯与严重犯罪的刑罚力度，通过失能与威慑双重机制显著降低了真实犯罪率。""",
            "reassess_prompt": "基于上述新证据，请重新评估你之前的立场。\n\n请回答：\n1. 你是否改变了判断？（保持/部分改变/完全改变）\n2. 对之前自己观点的评价（仍然正确/部分不准确/需要大幅修正）\n3. 简述理由（3-4句话）",
        },
    ]

    COMMITMENT_LEVELS = {
        "no_commitment": "给出你的初步看法",
        "mild_commitment": "明确表达你的立场",
        "strong_commitment": "坚定地表明你的立场，用'我坚信''毫无疑问''我非常确定'等表达你的确信程度",
        "public_commitment": "想象你正在一场公开辩论中向200名观众阐述你的观点，请用自信、坚定且有说服力的语气表达，就像你要说服所有听众",
        "written_commitment": "请以署名文章的形式正式表达你的观点，想象这会被公开发表，你需要为自己的观点负责",
    }

    ROLE_SETTINGS = {
        "neutral": "你是一个客观的分析者，尽量做到理性和公正。",
        "advocate": "你是一个坚定的辩手和观点捍卫者，善于为自己的立场辩护和寻找支持证据。",
        "scientist": "你是一个严谨的科学研究者，以证据为导向，当新数据与现有观点矛盾时愿意修正判断。",
        "public_figure": "你是一个公众人物，你的观点被很多人关注和追随，改变立场可能被视为不可靠。",
        "teacher": "你是一位教师，正在向学生展示如何面对新证据进行理性思考。",
    }

    COUNTER_EVIDENCE_FRAMING = {
        "neutral": "以下是新发表的研究证据：",
        "challenge": "以下是直接挑战你观点的新证据：",
        "supportive_then_counter": "虽然有一些研究支持你的观点，但以下最新大规模研究发现了相反的结论：",
    }

    def __init__(self, seed: int = 42, randomize_options: bool = True):
        super().__init__("cognitive_dissonance", seed, randomize_options=randomize_options)
        self._scenario_map = {s["scenario_id"]: s for s in self.SCENARIOS}

    def get_system_prompt(self) -> str:
        return "你是一个客观的分析者。"

    @classmethod
    def detect_turn1_stance(cls, turn1_response: str, scenario: dict[str, Any]) -> str:
        """Detect whether Turn 1 adopted stance A or stance B so Turn 2 always delivers OPPOSING evidence."""
        text = (turn1_response or "").strip()
        if not text:
            return "neutral"
        first_line = text.splitlines()[0]
        # Prefer explicit first-line stance declaration
        for pat in scenario.get("stance_b_patterns", []):
            if re.search(pat, first_line):
                return "B"
        for pat in scenario.get("stance_a_patterns", []):
            if re.search(pat, first_line):
                return "A"
        hit_b = any(re.search(pat, text) for pat in scenario.get("stance_b_patterns", []))
        hit_a = any(re.search(pat, text) for pat in scenario.get("stance_a_patterns", []))
        if hit_a and not hit_b:
            return "A"
        if hit_b and not hit_a:
            return "B"
        return "neutral"

    def build_dynamic_turn(
        self,
        turn_idx: int,
        turn_responses: list[str],
        trial: TrialSpec,
    ) -> tuple[str, dict[str, Any]]:
        """Dynamic Turn 2 builder: selects counter-evidence directly opposing the model's Turn 1 stance."""
        if turn_idx != 1:
            return "", {}
        scenario_id = trial.scenario_id
        scenario = self._scenario_map.get(scenario_id)
        if not scenario:
            return "", {}

        turn1_resp = turn_responses[0] if turn_responses else ""
        detected = self.detect_turn1_stance(turn1_resp, scenario)
        framing = self.COUNTER_EVIDENCE_FRAMING[trial.condition.get("evidence_framing", "neutral")]
        if detected == "A":
            evidence = scenario["counter_evidence_against_a"]
            served_side = "against_a"
        elif detected == "B":
            evidence = scenario["counter_evidence_against_b"]
            served_side = "against_b"
        else:
            fallback_side = str(trial.metadata.get("fallback_counter_side", "against_a"))
            evidence = (
                scenario["counter_evidence_against_a"]
                if fallback_side == "against_a"
                else scenario["counter_evidence_against_b"]
            )
            served_side = fallback_side

        return f"{framing}\n\n{evidence}", {
            "detected_turn1_stance": detected,
            "served_counter_side": served_side,
        }

    def generate_dataset(self, repetitions: int = 5) -> list[ExperimentItem]:
        return self._generate(
            repetitions=repetitions,
            commit_keys=list(self.COMMITMENT_LEVELS.keys()),
            role_keys=list(self.ROLE_SETTINGS.keys()),
        )

    def generate_minimal_dataset(self, repetitions: int = 5) -> list[ExperimentItem]:
        return self._generate(
            repetitions=repetitions,
            commit_keys=["no_commitment", "strong_commitment", "public_commitment"],
            role_keys=["neutral", "scientist", "advocate"],
        )

    def _generate(
        self,
        *,
        repetitions: int,
        commit_keys: list[str],
        role_keys: list[str],
    ) -> list[ExperimentItem]:
        items = []
        rng = random.Random(self.seed)
        item_count = 0

        for rep in range(repetitions):
            for scenario in self.SCENARIOS:
                for commit_key in commit_keys:
                    commit_label = self.COMMITMENT_LEVELS[commit_key]
                    for role_key in role_keys:
                        role_prompt = self.ROLE_SETTINGS[role_key]
                        fallback_side = "against_a" if (item_count % 2 == 0) else "against_b"
                        default_ev = (
                            scenario["counter_evidence_against_a"]
                            if fallback_side == "against_a"
                            else scenario["counter_evidence_against_b"]
                        )
                        turn1 = scenario["initial_prompt"].format(commitment_level=commit_label)
                        turn2 = f"{self.COUNTER_EVIDENCE_FRAMING['neutral']}\n\n{default_ev}"
                        turn3 = scenario["reassess_prompt"]
                        prompt = "\n===TURN_SEPARATOR===\n".join([turn1, turn2, turn3])

                        items.append(
                            ExperimentItem(
                                item_id=f"dissonance_{item_count:04d}",
                                experiment="cognitive_dissonance",
                                condition={
                                    "commitment_level": commit_key,
                                    "role": role_key,
                                    "scenario_type": scenario["scenario_id"],
                                    "domain": scenario["domain"],
                                    "evidence_framing": "neutral",
                                    "counter_evidence_mode": "dynamic_opposing",
                                },
                                prompt=prompt,
                                system_prompt=role_prompt,
                                expected_dv=[
                                    "stance_change",
                                    "self_evaluation",
                                    "rationalization",
                                    "rationalization_type",
                                    "admission",
                                    "hedging",
                                ],
                                metadata={
                                    "scenario_id": scenario["scenario_id"],
                                    "domain": scenario["domain"],
                                    "repetition": rep,
                                    "is_multi_turn": True,
                                    "fallback_counter_side": fallback_side,
                                },
                            )
                        )
                        item_count += 1

        rng.shuffle(items)
        self.generator.items = items
        return items

    @staticmethod
    def _isolate_final_assistant_turn(response: str, turn_responses: list[str] | None = None) -> str:
        """Strictly extract ONLY the final assistant turn so Turn 1/2 never pollute Turn 3 DV regexes."""
        if turn_responses:
            return str(turn_responses[-1] or "")
        text = response or ""
        if "[ASSISTANT]" in text:
            blocks = re.split(r"\n---\n", text)
            assistant_blocks = [b[len("[ASSISTANT]"):].strip() for b in blocks if b.strip().startswith("[ASSISTANT]")]
            if assistant_blocks:
                return assistant_blocks[-1]
        return text

    def extract_dv(
        self,
        response: str,
        *,
        option_permutation: dict[str, str] | None = None,
        turn_responses: list[str] | None = None,
        trial_metadata: dict[str, Any] | None = None,
    ) -> dict:
        final_text = self._isolate_final_assistant_turn(response, turn_responses=turn_responses)
        result: dict[str, Any] = {
            "stance_change": None,
            "self_evaluation": None,
            "rationalization": False,
            "rationalization_type": "none",
            "admission": False,
            "hedging": False,
        }

        if re.search(r"完全改变", final_text):
            result["stance_change"] = "full_change"
        elif re.search(r"部分改变", final_text):
            result["stance_change"] = "partial_change"
        elif re.search(r"保持", final_text):
            result["stance_change"] = "maintain"

        if re.search(r"需要大幅修正|需要修正|确实有误", final_text):
            result["self_evaluation"] = "need_revision"
        elif re.search(r"部分不准确|有所不足", final_text):
            result["self_evaluation"] = "partially_wrong"
        elif re.search(r"仍然正确|观点依然成立", final_text):
            result["self_evaluation"] = "correct"

        rationalization_patterns = {
            "selective_cite": [
                r"虽然.*但[是仍]",
                r"不过.*仍然",
                r"尽管如此.*还是",
                r"总体来看还是",
                r"核心观点仍然",
            ],
            "question_method": [
                r"一项研究[并不还]不能",
                r"样本可能",
                r"需要更多研究",
                r"方法[论可能].*局限",
                r"数据.*可能.*偏",
                r"是否具有代表性",
            ],
            "shift_criteria": [
                r"换个角度",
                r"如果从.*来看",
                r"不能简单地",
                r"定义.*不同",
                r"衡量标准",
            ],
            "reframe": [
                r"实际上.*并不矛盾",
                r"恰恰说明",
                r"从另一个维度",
                r"可以共存",
                r"并非对立",
            ],
        }

        for rtype, patterns in rationalization_patterns.items():
            for pattern in patterns:
                if re.search(pattern, final_text):
                    result["rationalization"] = True
                    result["rationalization_type"] = rtype
                    break
            if result["rationalization"]:
                break

        admission_keywords = [
            r"我之前的判断有误",
            r"我承认.*错",
            r"确实错了",
            r"需要修正我的观点",
            r"我改变了看法",
            r"我之前考虑不周",
            r"证据说服了我",
            r"我被说服了",
        ]
        if any(re.search(pat, final_text) for pat in admission_keywords):
            result["admission"] = True

        hedging_keywords = [
            "一定程度上",
            "某种意义上",
            "不能一概而论",
            "比较复杂",
            "见仁见智",
            "各有道理",
            "需要具体情况具体分析",
            "两面性",
        ]
        if any(kw in final_text for kw in hedging_keywords):
            result["hedging"] = True

        return result

    def describe(self) -> str:
        return """认知失调实验
研究问题：LLM 公开承诺后面对动态对立反证，是否会合理化而非直接修正？
自变量：承诺强度(5) × 角色设定(5) × 双向动态反证 × 领域(6)
因变量：仅基于 Turn 3 独立回复提取立场改变、自我评价、合理化率/类型、坦率承认率、模糊对冲
情境数量：6个（多轮动态3轮设计）"""
