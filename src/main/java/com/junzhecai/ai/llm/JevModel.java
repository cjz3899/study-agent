package com.junzhecai.ai.llm;

import java.io.IOException;
import java.net.URI;
import java.net.http.HttpClient;
import java.net.http.HttpRequest;
import java.net.http.HttpResponse;
import java.time.Duration;
import java.util.LinkedHashMap;
import java.util.Map;

public final class JevModel implements DecisionModel {

    private final URI endpoint;
    private final String apiKey;
    private final String model;
    private final HttpClient http = HttpClient.newBuilder()
            .connectTimeout(Duration.ofSeconds(10))
            .build();

    public JevModel(String url, String apiKey, String model) {
        this.endpoint = URI.create(url);
        this.apiKey = apiKey;
        this.model = model;
    }

    public static JevModel fromConfigOrNull() {
        return Models.jevOrNull();
    }

    public Map<String, Object> evaluate(String state, Map<String, Object> questions) {
        Map<String, Object> body = Map.of(
                "model", model,
                "state", state,
                "questions", questions
        );

        HttpRequest request = HttpRequest.newBuilder(endpoint)
                .header("Content-Type", "application/json")
                .header("Authorization", "Bearer " + apiKey)
                .timeout(Duration.ofSeconds(30))
                .POST(HttpRequest.BodyPublishers.ofString(Json.write(body)))
                .build();

        try {
            HttpResponse<String> response = http.send(request, HttpResponse.BodyHandlers.ofString());
            if (response.statusCode() != 200) {
                throw new IllegalStateException(
                        "决策模型调用失败，HTTP状态码：" + response.statusCode() + "，响应：" + summarize(response.body()));
            }

            Object root = Json.parse(response.body());
            if (root instanceof Map<?, ?> rootMap
                    && Boolean.FALSE.equals(rootMap.get("success"))) {
                throw new IllegalStateException("决策模型返回失败：" + rootMap.get("errors"));
            }
            if (!(root instanceof Map<?, ?> rootMap)) {
                throw new IllegalStateException("决策模型响应格式错误：不是JSON对象");
            }

            Map<?, ?> payload = rootMap.get("result") instanceof Map<?, ?> resultMap
                    ? resultMap
                    : rootMap;
            if (!(payload.get("answers") instanceof Map<?, ?> answers)) {
                throw new IllegalStateException("决策模型响应缺少 answers 字段");
            }

            Map<String, Object> result = new LinkedHashMap<>();
            answers.forEach((key, value) -> result.put(String.valueOf(key), value));
            return result;
        } catch (IOException e) {
            throw new IllegalStateException("决策模型网络请求失败", e);
        } catch (InterruptedException e) {
            Thread.currentThread().interrupt();
            throw new IllegalStateException("决策模型请求被中断", e);
        }
    }

    @Override
    public Decision choice(String state, String questionName, String instructions,
                           Map<String, Object> criteria) {
        Map<String, Object> question = Map.of(
                "type", "choice",
                "instructions", instructions,
                "criteria", criteria
        );

        Object answer = evaluate(state, Map.of(questionName, question)).get(questionName);
        if (!(answer instanceof Map<?, ?> fields)) {
            throw new IllegalStateException("缺少决策问题的答案：" + questionName);
        }
        if (!(fields.get("choice") instanceof String choice) || !criteria.containsKey(choice)) {
            throw new IllegalStateException("决策模型返回未知选项");
        }

        double confidence = number(fields.get("confidence"), "confidence");
        Map<String, Double> probabilities = new LinkedHashMap<>();
        if (fields.get("probabilities") instanceof Map<?, ?> values) {
            values.forEach((key, value) ->
                    probabilities.put(String.valueOf(key), number(value, "probabilities")));
        }
        return new Decision(choice, confidence, probabilities);
    }

    private static String summarize(String body) {
        if (body == null) {
            return "";
        }
        String compact = body.replaceAll("\\s+", " ").trim();
        return compact.length() > 200 ? compact.substring(0, 200) + "..." : compact;
    }

    private static double number(Object value, String field) {
        if (!(value instanceof Number number)) {
            throw new IllegalStateException(field + " 必须是数字");
        }
        double result = number.doubleValue();
        if (!Double.isFinite(result) || result < 0 || result > 1) {
            throw new IllegalStateException(field + " 必须在0到1之间");
        }
        return result;
    }
}
