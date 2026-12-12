package com.junzhecai.ai.llm;

/**
 * 对话消息记录（M1 最小版）。
 * <p>
 * 大模型接口是无状态的，每次请求都要把完整对话历史打包发过去，
 * 通过 {@code role} 区分发言人角色：
 * <ul>
 *   <li>{@code system}：系统指令，设定智能体的人设、规则与输出边界；</li>
 *   <li>{@code user}：用户输入的问题或指令；</li>
 *   <li>{@code assistant}：大模型历史回复。</li>
 * </ul>
 * 到了 M2 引入工具调用后，还会扩展出 {@code toolCalls} 与 {@code toolCallId} 字段。
 *
 * @param role    消息角色（system / user / assistant）
 * @param content 消息文本内容
 */
public record Message(String role, String content) {

    // 构造系统提示词消息（定人设与规则）
    public static Message system(String content) {
        return new Message("system", content);
    }

    // 构造用户消息
    public static Message user(String content) {
        return new Message("user", content);
    }

    // 构造助手回复消
    public static Message assistant(String content) {
        return new Message("assistant", content);
    }
}
