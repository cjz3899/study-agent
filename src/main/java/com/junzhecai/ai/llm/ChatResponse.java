package com.junzhecai.ai.llm;

import java.util.List;

/**
 * 支持工具调用的模型响应体
 *
 * @param content   模型生成的文本内容
 * @param toolCalls 模型调用的工具列表
 */
public record ChatResponse(String content, List<ToolCall> toolCalls) {

    public boolean hasToolsCalls() {
        return toolCalls != null && !toolCalls.isEmpty();
    }
}
