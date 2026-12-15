package com.junzhecai.ai.llm;


import java.util.List;

public record Message(String role, String content, List<ToolCall> toolCalls, String toolCallId) {

    public Message(String role, String content) {
        this(role, content, null, null);
    }

    // 构造系统提示词消息（定人设与规则）
    public static Message system(String content) {
        return new Message("system", content);
    }

    // 构造用户消息
    public static Message user(String content) {
        return new Message("user", content);
    }

    // 构造助手回复消息
    public static Message assistant(String content) {
        return new Message("assistant", content);
    }

    // 模型发起工具调用请求时，原样存入历史的 assistant 消息
    public static Message assistantToolCalls(List<ToolCall> toolCalls) {
        return new Message("assistant", "", toolCalls, null);
    }

    // 宿主执行完工具后回填的结果消息，按 toolCallId 对号入座
    public static Message tool(String toolCallId, String content) {
        return new Message("tool", content, null, toolCallId);
    }

}
