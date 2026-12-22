package com.junzhecai.ai.llm;

import java.io.IOException;
import java.net.URI;
import java.net.http.HttpClient;
import java.net.http.HttpRequest;
import java.net.http.HttpResponse;
import java.time.Duration;
import java.util.*;

/**
 * OpenAI 兼容协议 HTTP 客户端（M1 最小版）
 */
public final class OpenAiChatModel implements ChatModel {

    private final String baseUrl;
    private final String apiKey;
    private final String model;
    private final HttpClient http = HttpClient.newBuilder()
            .connectTimeout(Duration.ofSeconds(15))
            .build();

    public OpenAiChatModel(String baseUrl, String apiKey, String model) {
        this.baseUrl = baseUrl.replaceAll("/+$", "");
        this.apiKey = apiKey;
        this.model = model;
    }

    @Override
    public String chat(List<Message> messages) {
        return chat(messages, List.of()).content();
    }

    @Override
    public ChatResponse chat(List<Message> messages, List<Map<String, Object>> tools) {
        Map<String, Object> body = new LinkedHashMap<>();
        body.put("model", model);
        body.put("messages", messages.stream()
                .map(OpenAiChatModel::toWire)
                .toList());

        if (tools != null && !tools.isEmpty()) {
            body.put("tools", tools);
        }

        body.put("temperature", 0.7);

        HttpRequest request = HttpRequest.newBuilder()
                .uri(URI.create(baseUrl + "/chat/completions"))
                .header("Content-Type", "application/json")
                .header("Authorization", "Bearer " + apiKey)
                .timeout(Duration.ofSeconds(120))
                .POST(HttpRequest.BodyPublishers.ofString(Json.write(body)))
                .build();

        try {
            HttpResponse<String> response = http.send(
                    request,
                    HttpResponse.BodyHandlers.ofString()
            );

            if (response.statusCode() != 200) {
                throw new IllegalStateException(
                        "模型调用失败 HTTP "
                                + response.statusCode()
                                + "，响应内容："
                                + response.body()
                );
            }
            return parseResponse(response.body());
        } catch (IOException e) {
            throw new RuntimeException(
                    "调用模型网络异常：" + e.getMessage(),
                    e
            );
        } catch (InterruptedException e) {
            Thread.currentThread().interrupt();
            throw new RuntimeException(
                    "模型调用被中断",
                    e
            );
        }
    }

    private static ChatResponse parseResponse(String responseBody) {
        Object root = Json.parse(responseBody);

        if (!(root instanceof Map<?, ?> rootMap) || !(rootMap.get("choices") instanceof List<?> choices) || choices.isEmpty()) {
            throw new IllegalStateException("模型响应缺少有效的 choices 字段");
        }

        Object first = choices.getFirst();

        if (!(first instanceof Map<?, ?> firstMap) || !(firstMap.get("message") instanceof Map<?, ?> messageMap)) {
            throw new IllegalStateException("模型响应缺少 message 字段");
        }

        Object contentValue = messageMap.get("content");

        String content = contentValue == null ? "" : String.valueOf(contentValue);

        List<ToolCall> calls = new ArrayList<>();

        Object rawCalls = messageMap.get("tool_calls");
        if (rawCalls == null) {
            return new ChatResponse(content, List.of());
        }
        if (!(rawCalls instanceof List<?> callList)) {
            throw new IllegalStateException("tool_calls 必须是数组");
        }

        Set<String> callIds = new HashSet<>();

        for (Object item : callList) {
            if (!(item instanceof Map<?, ?> call)
                    || !"function".equals(call.get("type"))
                    || !(call.get("id") instanceof String id)
                    || id.isBlank()
                    || !(call.get("function") instanceof Map<?, ?> function)
                    || !(function.get("name") instanceof String name)
                    || name.isBlank()
                    || !(function.get("arguments") instanceof String arguments)) {
                throw new IllegalStateException("模型返回了无效的工具调用");
            }

            if (!callIds.add(id)) {
                throw new IllegalStateException("工具调用编号重复：" + id);
            }

            calls.add(new ToolCall(id, name, arguments));
        }

        return new ChatResponse(content, List.copyOf(calls));
    }

    private static Map<String, Object> toWire(Message message) {
        Map<String, Object> wire = Json.obj();

        wire.put("role", message.role());

        if (message.toolCalls() != null && !message.toolCalls().isEmpty()) {
            List<Map<String, Object>> calls = message.toolCalls().stream()
                    .map(OpenAiChatModel::toToolCall)
                    .toList();
            wire.put("tool_calls", calls);
            if (message.content() != null && !message.content().isBlank()) {
                wire.put("content", message.content());
            }
        } else {
            wire.put(
                    "content",
                    message.content() == null ? "" : message.content()
            );
        }

        if ("tool".equals(message.role())) {
            wire.put("tool_call_id", message.toolCallId());
        }

        return wire;
    }

    private static Map<String, Object> toToolCall(ToolCall toolCall) {
        Map<String, Object> function = Json.obj();
        function.put("name", toolCall.name());
        function.put("arguments", toolCall.argumentsJson());

        Map<String, Object> call = Json.obj();
        call.put("id", toolCall.id());
        call.put("type", "function");
        call.put("function", function);

        return call;
    }

}
