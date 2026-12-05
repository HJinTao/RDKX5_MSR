"""100% 离线养生规则库：结合现代健康管理与中医情志养生理念输出可执行建议。"""

from __future__ import annotations

from src.common.models import AdviceCard


def evaluate_offline_advice(
    *,
    wellness_score: int,
    stress_score: int,
    fatigue_score: int,
    dominant_emotion: str,
    micro_expression_tag: str,
) -> AdviceCard:
    """根据当前窗口内的微表情与健康指标，匹配最贴合的离线养生处方。"""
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
            voice_text="检测到您有些疲惫了，建议先远眺二十秒，喝口温水稍微活动一下肩颈。",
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
            voice_text="检测到您的情绪略微紧绷，请跟着做三次深长呼吸，慢慢放松双肩与眉心。",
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
            voice_text="您刚才微微皱眉了哦，记得放松眉心、挺直腰背，给眼睛和大脑喘口气。",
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
            voice_text="您现在气色和状态都很棒，继续保持这份轻松愉悦的节奏，记得定时喝水哦。",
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
        voice_text="当前身心状态平和稳定，继续保持规律作息与轻松节奏就好。",
    )
