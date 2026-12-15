package com.junzhecai.ai.llm;

import java.io.IOException;
import java.net.URI;
import java.net.http.HttpClient;
import java.net.http.HttpRequest;
import java.net.http.HttpResponse;
import java.time.Duration;
import java.util.LinkedHashMap;
import java.util.List;
import java.util.Map;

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
        Map<String, Object> body = new LinkedHashMap<>();
        body.put("model", model);
        body.put("messages", messages.stream()
                .map(m -> Map.of(
                        "role", m.role(),
                        "content", m.content() == null ? "" : m.content()))
                .toList());
        body.put("temperature", 0.7);

        HttpRequest request = HttpRequest.newBuilder()
                .uri(URI.create(baseUrl + "/chat/completions"))
                .header("Content-Type", "application/json")
                .header("Authorization", "Bearer " + apiKey)
                .timeout(Duration.ofSeconds(120))
                .POST(HttpRequest.BodyPublishers.ofString(Json.write(body)))
                .build();

        try {
            HttpResponse<String> response = http.send(request, HttpResponse.BodyHandlers.ofString());
            if (response.statusCode() != 200) {
                throw new IllegalStateException("模型调用失败 HTTP " + response.statusCode() + ": " + response.body());
            }

            Object root = Json.parse(response.body());
            if (!(root instanceof Map<?, ?> rootMap)
                    || !(rootMap.get("choices") instanceof List<?> choices)
                    || choices.isEmpty()) {
                throw new IllegalStateException("模型响应缺少有效的 choices 字段: " + response.body());
            }

            Object first = choices.getFirst();
            if (!(first instanceof Map<?, ?> firstMap)
                    || !(firstMap.get("message") instanceof Map<?, ?> messageMap)) {
                throw new IllegalStateException("模型响应缺少 message 字段: " + response.body());
            }

            Object content = messageMap.get("content");
            return content == null ? "" : String.valueOf(content);
        } catch (IOException e) {
            throw new RuntimeException("调用大模型网络异常: " + e.getMessage(), e);
        } catch (InterruptedException e) {
            Thread.currentThread().interrupt();
            throw new RuntimeException("调用大模型被中断", e);
        }
    }
}
