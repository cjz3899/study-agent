package com.junzhecai.ai.llm;

import com.sun.net.httpserver.HttpServer;

import java.io.IOException;
import java.net.InetSocketAddress;
import java.nio.charset.StandardCharsets;
import java.util.List;
import java.util.Map;
import java.util.Objects;
import java.util.concurrent.CopyOnWriteArrayList;
import java.util.concurrent.atomic.AtomicInteger;

public final class JevModelCheck {

    public static void main(String[] args) throws IOException {
        List<String> requests = new CopyOnWriteArrayList<>();

        AtomicInteger index = new AtomicInteger();

        List<String> responses = List.of(
                """
                        {
                          "answers": {
                            "intent": {
                              "type": "choice",
                              "choice": "weather",
                              "confidence": 0.96,
                              "probabilities": {
                                "weather": 0.96,
                                "math": 0.01,
                                "chat": 0.03
                              }
                            }
                          }
                        }
                        """,
                """
                        {
                          "answers": {
                            "intent": {
                              "choice": "math",
                              "confidence": 1
                            }
                          }
                        }
                        """,
                """
                        {
                          "answers": {}
                        }
                        """,
                """
                        {
                          "answers": {
                            "intent": {
                              "choice": "unknown",
                              "confidence": 0.91
                            }
                          }
                        }
                        """,
                """
                        {
                          "answers": {
                            "intent": {
                              "choice": "weather",
                              "confidence": 1.8
                            }
                          }
                        }
                        """,
                """
                        {
                          "result": {
                            "model": "clef-flash",
                            "answers": {
                              "intent": {
                                "type": "choice",
                                "choice": "chat",
                                "confidence": 0.9085,
                                "probabilities": {
                                  "weather": 0.0205,
                                  "math": 0.0108,
                                  "chat": 0.9687
                                }
                              }
                            }
                          },
                          "success": true,
                          "errors": [],
                          "messages": []
                        }
                        """
        );

        HttpServer server = HttpServer.create(
                new InetSocketAddress("127.0.0.1", 0),
                0
        );

        server.createContext("/v1/systemone", exchange -> {
            try (exchange) {
                String request = new String(
                        exchange.getRequestBody().readAllBytes(),
                        StandardCharsets.UTF_8
                );

                requests.add(request);

                int current = index.getAndIncrement();

                if (current >= responses.size()) {
                    byte[] errorBody = "{\"success\":false,\"errors\":[{\"code\":1003,\"message\":\"model not found\"}]}"
                            .getBytes(StandardCharsets.UTF_8);
                    exchange.getResponseHeaders().set("Content-Type", "application/json; charset=UTF-8");
                    exchange.sendResponseHeaders(503, errorBody.length);
                    exchange.getResponseBody().write(errorBody);
                    return;
                }

                byte[] bytes = responses.get(current)
                        .getBytes(StandardCharsets.UTF_8);

                exchange.getResponseHeaders().set(
                        "Content-Type",
                        "application/json; charset=UTF-8"
                );

                exchange.sendResponseHeaders(200, bytes.length);

                exchange.getResponseBody().write(bytes);
            }
        });

        server.start();

        try {
            String url = "http://127.0.0.1:"
                    + server.getAddress().getPort()
                    + "/v1/systemone";

            JevModel model = new JevModel(
                    url,
                    "test-key",
                    "test-jev-model"
            );

            Map<String, Object> criteria = Map.of(
                    "weather", "天气查询",
                    "math", "数学计算",
                    "chat", "普通聊天"
            );

            DecisionModel.Decision first = model.choice(
                    "北京天气怎么样？",
                    "intent",
                    "用户想做什么？",
                    criteria
            );

            equal("weather", first.choice(), "分类结果");
            equal(0.96, first.confidence(), "置信度");

            equal(
                    0.96,
                    first.probabilities().get("weather"),
                    "天气概率"
            );

            equal(
                    0.01,
                    first.probabilities().get("math"),
                    "计算概率"
            );

            Map<?, ?> body = asMap(Json.parse(requests.getFirst()));

            equal("test-jev-model", body.get("model"), "决策模型名称");

            equal(
                    "北京天气怎么样？",
                    body.get("state"),
                    "决策输入"
            );

            Map<?, ?> questions = asMap(body.get("questions"));

            Map<?, ?> intent = asMap(questions.get("intent"));

            equal("choice", intent.get("type"), "决策题型");
            equal(criteria, intent.get("criteria"), "分类选项");
            equal("用户想做什么？", intent.get("instructions"), "决策说明");

            passed("决策请求体结构");
            passed("决策响应解析");
            passed("概率分布解析");

            DecisionModel.Decision second = model.choice(
                    "计算12*8",
                    "intent",
                    "用户想做什么？",
                    criteria
            );

            equal("math", second.choice(), "整数置信度分类");
            equal(1.0, second.confidence(), "整数置信度解析");
            equal(Map.of(), second.probabilities(), "缺省概率分布");

            passed("整数置信度与可选概率字段");

            expectFailure(
                    () -> model.choice("测试", "intent", "测试问题", criteria),
                    "缺少决策问题的答案"
            );

            passed("缺失决策答案");

            expectFailure(
                    () -> model.choice("测试", "intent", "测试问题", criteria),
                    "未知选项"
            );

            passed("非法分类选项");

            expectFailure(
                    () -> model.choice("测试", "intent", "测试问题", criteria),
                    "必须在0到1之间"
            );

            passed("非法置信度范围");

            DecisionModel.Decision wrapped = model.choice(
                    "今天怎么样",
                    "intent",
                    "用户想做什么？",
                    criteria
            );

            equal("chat", wrapped.choice(), "result 包装下的分类结果");
            equal(0.9085, wrapped.confidence(), "result 包装下的置信度");
            equal(0.9687, wrapped.probabilities().get("chat"), "result 包装下的概率");

            passed("Cloudflare result 包装响应解析");

            expectFailure(
                    () -> model.choice("测试", "intent", "测试问题", criteria),
                    "503"
            );
            expectFailure(
                    () -> model.choice("测试", "intent", "测试问题", criteria),
                    "model not found"
            );

            passed("HTTP异常处理");

            equal(8, requests.size(), "HTTP请求总数");

            System.out.println();
            System.out.println("Step06 JevModel HTTP 协议自测全部通过！");

        } finally {
            server.stop(0);
        }
    }

    private static Map<?, ?> asMap(Object value) {
        if (value instanceof Map<?, ?> map) {
            return map;
        }

        throw new AssertionError("期望JSON对象，实际为：" + value);
    }

    private static void expectFailure(Runnable action, String expected) {
        try {
            action.run();

            throw new AssertionError("预期出现异常：" + expected);
        } catch (IllegalStateException e) {
            if (!e.getMessage().contains(expected)) {
                throw new AssertionError(
                        "异常内容不匹配：" + e.getMessage(),
                        e
                );
            }
        }
    }

    private static void equal(Object expected, Object actual, String field) {
        if (!Objects.equals(expected, actual)) {
            throw new AssertionError(
                    field + " 不匹配，期望=" + expected + "，实际=" + actual
            );
        }
    }

    private static void passed(String name) {
        System.out.println("[通过] " + name);
    }
}