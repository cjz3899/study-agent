package com.junzhecai.ai.llm;

import java.util.List;

/**
 * 离线演示模型（Mock）。
 * <p>
 * 当本地未配置真实 API Key 时自动启用，让你不用花钱买 Key 也能把 Step01/Step02
 * 完整跑通，并直观对比「有 System Prompt」和「无 System Prompt」的差异。
 */
public final class MockChatModel implements ChatModel {

    @Override
    public String chat(List<Message> messages) {
        String systemPrompt = messages.stream()
                .filter(m -> "system".equals(m.role()))
                .map(Message::content)
                .findFirst()
                .orElse(null);

        String lastUser = "";
        for (int i = messages.size() - 1; i >= 0; i--) {
            if ("user".equals(messages.get(i).role())) {
                lastUser = messages.get(i).content();
                break;
            }
        }

        if (systemPrompt != null && !systemPrompt.isBlank()) {
            return "[Mock 模型 · 已注入 System Prompt(" + systemPrompt.length() + "字)] "
                    + "结论：智能体是能感知环境、做决策并调用工具完成任务的系统（就像给大脑装上手脚与记事本）。"
                    + "（针对你的问题：「" + lastUser + "」）";
        }

        return "[Mock 模型 · 无 System Prompt] 你好！我是刚起步的最小对话智能体（Step01），"
                + "现在只会一问一答（针对你的输入：「" + lastUser + "」）。";
    }
}
