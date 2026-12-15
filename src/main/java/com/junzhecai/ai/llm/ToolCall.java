package com.junzhecai.ai.llm;

/**
 * 模型发起的单次工具调用请求
 *
 * @param id            工具调用的唯一标识符
 * @param name          工具调用的名称
 * @param argumentsJson 工具调用的参数，JSON 格式字符串
 */
public record ToolCall(String id, String name, String argumentsJson) {
}
