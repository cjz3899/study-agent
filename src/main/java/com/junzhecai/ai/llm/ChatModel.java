package com.junzhecai.ai.llm;

import java.util.List;

/**
 * 大模型统一抽象接口（面向接口编程）。
 * <p>
 * 所有智能体（Step01 / Step02 / 后续工具循环）只依赖这个接口，不直接绑定
 * OpenAI、DeepSeek 或某个具体厂商的 SDK。这样可以在不改一行 Agent 代码的前提下：
 * <ul>
 *   <li>无 Key 时注入 {@link MockChatModel} 离线学习；</li>
 *   <li>有 Key 时切换成 {@link OpenAiChatModel} 调用任意 OpenAI 兼容模型；</li>
 *   <li>单元测试时替换为确定性的桩模型。</li>
 * </ul>
 */
public interface ChatModel {

    // 发送一轮对话消息列表，返回模型生成的文本内容
    String chat(List<Message> messages);
}
