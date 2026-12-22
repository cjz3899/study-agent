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

public final class OpenAiChatModelCheck {

    public static void main(String[] args) throws IOException {
        List<String> requests = new CopyOnWriteArrayList<>();

        List<String> responses = List.of(
                """
                        {
                          "choices": [
                            {
                              "message": {
                                "role": "assistant",
                                "content": "普通对话成功"
                              }
                            }
                          ]
                        }
                        """,
                """
                        {
                          "choices": [
                            {
                              "message": {
                                "role": "assistant",
                                "content": null,
                                "tool_calls": [
                                  {
                                    "id": "call_001",
                                    "type": "function",
                                    "function": {
                                      "name": "calculator",
                                      "arguments": "{\\"expression\\":\\"12*8\\"}"
                                    }
                                  }
                                ]
                              }
                            }
                          ]
                        }
                        """,
                """
                        {
                          "choices": [
                            {
                              "message": {
                                "role": "assistant",
                                "content": "12乘以8等于96。"
                              }
                            }
                          ]
                        }
                        """
        );

        AtomicInteger index = new AtomicInteger();

        HttpServer server = HttpServer.create(
                new InetSocketAddress("127.0.0.1", 0),
                0
        );

        server.createContext("/v1/chat/completions", exchange -> {
            try (exchange) {
                String body = new String(
                        exchange.getRequestBody().readAllBytes(),
                        StandardCharsets.UTF_8
                );

                requests.add(body);

                int current = index.getAndIncrement();

                if (current >= responses.size()) {
                    exchange.sendResponseHeaders(500, -1);
                    return;
                }

                byte[] response = responses.get(current)
                        .getBytes(StandardCharsets.UTF_8);

                exchange.getResponseHeaders().set(
                        "Content-Type",
                        "application/json; charset=UTF-8"
                );

                exchange.sendResponseHeaders(200, response.length);

                exchange.getResponseBody().write(response);
            }
        });

        server.start();

        try {
            String baseUrl = "http://127.0.0.1:"
                    + server.getAddress().getPort()
                    + "/v1";

            OpenAiChatModel model = new OpenAiChatModel(
                    baseUrl,
                    "test-key",
                    "test-model"
            );

            String directAnswer = model.chat(
                    List.of(Message.user("你好"))
            );

            equal("普通对话成功", directAnswer, "普通文本回答");

            Map<?, ?> firstRequest = asMap(Json.parse(requests.get(0)));

            equal(false, firstRequest.containsKey("tools"), "普通请求工具字段");
            equal("test-model", firstRequest.get("model"), "模型名称");

            System.out.println("[通过] 普通文本请求兼容");

            List<Map<String, Object>> tools = List.of(
                    Map.of(
                            "type", "function",
                            "function", Map.of(
                                    "name", "calculator",
                                    "description", "计算四则运算",
                                    "parameters", Map.of(
                                            "type", "object",
                                            "properties", Map.of(
                                                    "expression", Map.of(
                                                            "type", "string"
                                                    )
                                            ),
                                            "required", List.of("expression")
                                    )
                            )
                    )
            );

            Message question = Message.user("计算12*8");

            ChatResponse reply = model.chat(
                    List.of(question),
                    tools
            );

            equal(true, reply.hasToolsCalls(), "工具调用状态");
            equal("", reply.content(), "空文本处理");
            equal(1, reply.toolCalls().size(), "工具调用数量");

            ToolCall call = reply.toolCalls().getFirst();

            equal("call_001", call.id(), "工具调用编号");
            equal("calculator", call.name(), "工具名称");
            equal(
                    "{\"expression\":\"12*8\"}",
                    call.argumentsJson(),
                    "工具参数字符串"
            );

            Map<?, ?> secondRequest = asMap(Json.parse(requests.get(1)));

            equal(tools, secondRequest.get("tools"), "工具清单序列化");

            System.out.println("[通过] tools 请求字段");
            System.out.println("[通过] tool_calls 响应解析");

            List<Message> history = List.of(
                    question,
                    Message.assistantToolCalls(reply.toolCalls()),
                    Message.tool(call.id(), "96.0")
            );

            ChatResponse finalReply = model.chat(history, tools);

            equal(false, finalReply.hasToolsCalls(), "最终回答工具状态");
            equal("12乘以8等于96。", finalReply.content(), "最终回答");

            Map<?, ?> thirdRequest = asMap(Json.parse(requests.get(2)));

            List<?> messages = asList(thirdRequest.get("messages"));

            equal(3, messages.size(), "历史消息数量");

            Map<?, ?> assistant = asMap(messages.get(1));

            equal("assistant", assistant.get("role"), "申请消息角色");

            List<?> toolCalls = asList(assistant.get("tool_calls"));

            Map<?, ?> wireCall = asMap(toolCalls.getFirst());

            equal("call_001", wireCall.get("id"), "申请编号");
            equal("function", wireCall.get("type"), "工具类型");

            Map<?, ?> function = asMap(wireCall.get("function"));

            equal("calculator", function.get("name"), "序列化工具名称");
            equal(
                    "{\"expression\":\"12*8\"}",
                    function.get("arguments"),
                    "序列化工具参数"
            );

            Map<?, ?> toolMessage = asMap(messages.get(2));

            equal("tool", toolMessage.get("role"), "回填消息角色");
            equal("call_001", toolMessage.get("tool_call_id"), "回填编号");
            equal("96.0", toolMessage.get("content"), "回填内容");
            equal(3, requests.size(), "HTTP 请求总数");

            System.out.println("[通过] assistant 工具申请序列化");
            System.out.println("[通过] tool 工具结果序列化");
            System.out.println("[通过] 最终回答解析");

            System.out.println();
            System.out.println("Step04 HTTP 协议自测全部通过！");

        } finally {
            server.stop(0);
        }
    }

    private static Map<?, ?> asMap(Object value) {
        if (value instanceof Map<?, ?> map) {
            return map;
        }

        throw new AssertionError("期望 JSON 对象，实际为：" + value);
    }

    private static List<?> asList(Object value) {
        if (value instanceof List<?> list) {
            return list;
        }

        throw new AssertionError("期望 JSON 数组，实际为：" + value);
    }

    private static void equal(Object expected, Object actual, String field) {
        if (!Objects.equals(expected, actual)) {
            throw new AssertionError(
                    field + " 不匹配，期望=" + expected + "，实际=" + actual
            );
        }
    }
}