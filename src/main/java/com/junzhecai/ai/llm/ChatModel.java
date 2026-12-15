package com.junzhecai.ai.llm;

import java.util.List;
import java.util.Map;


public interface ChatModel {

    // 发送一轮对话消息列表，返回模型生成的文本内容
    String chat(List<Message> messages);

    /**
     * 支持原生 Function Calling 的对话接口
     *
     * @param messages 对话历史
     * @param tools    OpenAI tools Schema 列表（为空时不传 tools）
     * @return 包含文本或工具调用请求的响应
     */
    default ChatResponse chat(List<Message> messages, List<Map<String, Object>> tools) {
        return new ChatResponse(chat(messages), List.of());
    }
}
