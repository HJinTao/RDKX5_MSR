"""100% 离线养生规则库：结合现代健康管理与中医情志养生理念输出可执行建议。"""

from __future__ import annotations

from src.common.models import AdviceCard

# 固定离线语音提示词映射表（供 Mac 端离线合成自然语音包与板端/网页端按 key 零延迟回放）
OFFLINE_VOICE_PRESETS: dict[str, str] = {
    "fatigue_warn": "检测到您有些疲惫了，建议先远眺二十秒，喝口温水稍微活动一下肩颈。",
    "stress_warn": "检测到您的情绪略微紧绷，请跟着做三次深长呼吸，慢慢放松双肩与眉心。",
    "posture_notice": "检测到您距离屏幕偏近或有些低头，建议稍微后仰坐正，放松一下眼周与颈椎。",
    "tense_notice": "您刚才微微皱眉了哦，记得放松眉心、挺直腰背，给眼睛和大脑喘口气。",
    "happy_good": "您现在气色和状态都很棒，继续保持这份轻松愉悦的节奏，记得定时喝水哦。",
    "calm_good": "当前身心状态平和稳定，继续保持规律作息与轻松节奏就好。",
}


def build_standby_advice() -> AdviceCard:
    """无人入镜待机时的默认提示卡片（不触发语音打扰）。"""
    return AdviceCard(
        level="good",
        title="等待人脸入镜 · 实时微表情健康镜就绪",
        badge="等待入镜",
        summary="请自然正对摄像头入座，系统将在 3 秒内自动校准个人静息基线并实时解读微表情健康信号。",
        micro_decode="端侧视觉感知待机中，所有人脸特征计算均在本地离线完成。",
        actions=[
            "保持距屏幕约 50~70 厘米的舒适视距，双眼平视前方。",
            "入镜前 3 秒自然放松即可完成个人基线校准，换人入座会自动重新校准。",
            "答辩演示亦可随时点击顶部「演示视频」或「模拟场景」一键切换。",
        ],
        tcm_tip="中医情志贴士：安坐松肩、神气内敛，良好的体态与心境是日常养生的第一步。",
        voice_text="",
        voice_key="",
    )


def evaluate_offline_advice(
    *,
    wellness_score: int,
    stress_score: int,
    fatigue_score: int,
    dominant_emotion: str,
    micro_expression_tag: str,
    posture_status: str = "端正自然",
) -> AdviceCard:
    """根据当前窗口内的微表情、疲劳与坐姿视距指标，匹配最贴合的离线养生处方。"""
    if fatigue_score >= 65 or dominant_emotion == "fatigued":
        return AdviceCard(
            level="warning",
            title="检测到明显疲惫信号 · 建议立即护眼小憩",
            badge="疲劳预警",
            summary=f"近期频繁捕捉到「{micro_expression_tag}」，综合疲劳指数达 {fatigue_score} 分，说明用眼与脑力消耗偏高。",
            micro_decode="眼睑轻垂、眨眼节律放缓与面部肌肉松弛，往往早于主观困意 10~15 分钟出现。",
            actions=[
                "立即执行 20-20-20 护眼法：远眺 6 米外景物 20 秒，缓解睫状肌痉挛。",
                "双手搓热轻敷眼周 15 秒，再以指腹轻揉太阳穴与睛明穴各 10 圈。",
                "起身倒一杯 40℃ 温开水慢饮，顺势做 3 次扩胸伸展促进脑部供氧。",
            ],
            tcm_tip="中医情志贴士：《黄帝内经》云“久视伤血”，适当闭目养神 3 分钟可涵养肝血、恢复神采。",
            voice_text=OFFLINE_VOICE_PRESETS["fatigue_warn"],
            voice_key="fatigue_warn",
        )

    if stress_score >= 62 or dominant_emotion == "anxious":
        return AdviceCard(
            level="warning",
            title="情绪偏向紧绷 · 建议启动 1 分钟呼吸减压",
            badge="压力偏高",
            summary=f"微表情监测捕捉到「{micro_expression_tag}」，当前压力指数为 {stress_score} 分，交感神经可能处于紧绷状态。",
            micro_decode="持续的微抿嘴唇、眉心上挑或眼神高频游移，常反映隐性焦虑与注意力过载。",
            actions=[
                "跟随 4-7-8 呼吸节律：鼻吸 4 秒 → 屏息 7 秒 → 缓呼 8 秒，连续做 3 轮。",
                "有意识地将双肩下沉、松开上下牙关，释放咬肌与颈部紧张感。",
                "暂离当前任务 2 分钟，泡一杯陈皮玫瑰花茶或温热淡茶舒缓心神。",
            ],
            tcm_tip="中医情志贴士：思虑过度易致肝气郁结，深长缓呼配合轻拍两肋有助于疏肝理气。",
            voice_text=OFFLINE_VOICE_PRESETS["stress_warn"],
            voice_key="stress_warn",
        )

    if posture_status != "端正自然":
        return AdviceCard(
            level="notice",
            title=f"检测到{posture_status} · 建议调整视距与颈椎姿态",
            badge="护眼坐姿",
            summary=f"实时几何监测提示「{micro_expression_tag}」，不良视距或头颈倾角容易加速视疲劳与肩颈僵硬。",
            micro_decode="凑屏过近会让睫状肌持续高度调节，长期低头或歪头则会显著增加颈椎负荷。",
            actions=[
                "将身体自然向后靠回椅背，保持眼睛与屏幕相距一臂左右（约 50~70 厘米）。",
                "微微收下巴、头顶向上轻提，缓慢将脖子回正并做 2 次深长呼吸。",
                "轻揉颈后风池穴 10 秒，让紧绷的斜方肌与眼周肌肉同步放松。",
            ],
            tcm_tip="中医情志贴士：《千金要方》云“久坐伤肉”，端正头颈使督脉畅达，可有效预防头昏眼花。",
            voice_text=OFFLINE_VOICE_PRESETS["posture_notice"],
            voice_key="posture_notice",
        )

    if dominant_emotion == "tense" or stress_score >= 45:
        return AdviceCard(
            level="notice",
            title="高频轻皱眉 · 注意放松眉心与肩颈",
            badge="轻度紧张",
            summary=f"近期监测到「{micro_expression_tag}」出现频次上升（压力指数 {stress_score} 分），可能正在高度专注或略感烦躁。",
            micro_decode="很多人在专注盯屏时会不自觉皱眉，这类低幅度微表情长期累积容易引发紧张性头痛。",
            actions=[
                "用食指指腹从眉心（印堂穴）向两侧眉尾轻推 10 次，舒展额肌。",
                "做一组缓慢的颈部左右侧倾拉伸（每侧保持 10 秒），切忌猛甩头部。",
                "调柔和屏幕亮度并保持自然坐姿，让视线略低于屏幕顶边。",
            ],
            tcm_tip="中医情志贴士：轻推印堂穴有安神定志之效，可帮助快速化解眉间郁结。",
            voice_text=OFFLINE_VOICE_PRESETS["tense_notice"],
            voice_key="tense_notice",
        )

    if dominant_emotion == "happy" or wellness_score >= 86:
        return AdviceCard(
            level="good",
            title="神采奕奕 · 身心处于高活力状态",
            badge="状态极佳",
            summary=f"监测到「{micro_expression_tag}」，综合健康活力分高达 {wellness_score} 分，当前情绪积极、专注度良好。",
            micro_decode="眼角与嘴角自然舒展、呼吸节律平稳，说明身心正处于舒适高效的良性区间。",
            actions=[
                "趁现在状态极佳，优先推进最重要的学习或创作任务。",
                "保持每 45 分钟起身走动 2 分钟，避免久坐透支好状态。",
                "手边备一杯温水少量多次饮用，维持良好代谢节律。",
            ],
            tcm_tip="中医情志贴士：喜则气和志达、营卫通利，保持平和愉悦是日常最好的养生方式。",
            voice_text=OFFLINE_VOICE_PRESETS["happy_good"],
            voice_key="happy_good",
        )

    return AdviceCard(
        level="good",
        title="气定神闲 · 当前身心平衡度良好",
        badge="平和稳定",
        summary=f"当前面部特征呈现「{micro_expression_tag}」，健康综合评分 {wellness_score} 分，情绪与疲劳指标均处于理想区间。",
        micro_decode="微表情波动幅度平缓、无明显疲劳滞后，说明精力分配较为均衡。",
        actions=[
            "维持当前的用眼距离与舒缓呼吸节奏，不急不躁。",
            "每隔 40~50 分钟远眺窗外或做 1 分钟拉伸，预防隐性疲劳累积。",
            "午后可适量饮用清淡花草茶或温水，保持身心润泽。",
        ],
        tcm_tip="中医情志贴士：《素问》讲“恬淡虚无，真气从之”，平和稳定的心境最养正气。",
        voice_text=OFFLINE_VOICE_PRESETS["calm_good"],
        voice_key="calm_good",
    )
