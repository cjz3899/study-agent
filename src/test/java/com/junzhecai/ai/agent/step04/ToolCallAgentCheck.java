package com.junzhecai.ai.agent.step04;

import com.junzhecai.ai.llm.ChatModel;
import com.junzhecai.ai.llm.ChatResponse;
import com.junzhecai.ai.llm.Message;
import com.junzhecai.ai.llm.ToolCall;

import java.util.ArrayList;
import java.util.List;
import java.util.Map;
import java.util.Objects;

public final class ToolCallAgentCheck {

    public static void main(String[] args) {
        testDirectAnswer();
        testCalculator();
        testWeather();
        testMultipleToolsInOneRound();
        testMultipleRounds();
        testDivisionByZero();
        testMissingArgument();
        testInvalidArguments();
        testUnknownTool();
        testMaxRounds();
        testReset();

        System.out.println();
        System.out.println("Step04 Agent 全部 11 项自测通过！");
    }

    private static void testDirectAnswer() {
        ScriptedChatModel model = new ScriptedChatModel(
                answer("你好，我是智能体。")
        );

        ToolCallAgent agent = new ToolCallAgent.Impl(model);

        equal("你好，我是智能体。", agent.chat("你好"), "直接回答");
        equal(1, model.callCount(), "模型调用次数");
        equal(2, model.request(0).size(), "初始消息数量");
        equal(2, model.tools(0).size(), "工具定义数量");

        passed("直接回答");
    }

    private static void testCalculator() {
        ToolCall calculator = new ToolCall(
                "call_001",
                "calculator",
                "{\"expression\":\"12*8\"}"
        );

        ScriptedChatModel model = new ScriptedChatModel(
                calls(calculator),
                answer("12乘以8等于96。")
        );

        ToolCallAgent agent = new ToolCallAgent.Impl(model);

        equal("12乘以8等于96。", agent.chat("计算12*8"), "最终回答");
        equal(2, model.callCount(), "模型调用次数");
        equal(4, model.request(1).size(), "第二次请求消息数量");

        equal(
                Message.assistantToolCalls(List.of(calculator)),
                model.request(1).get(2),
                "工具申请消息"
        );

        equal(
                Message.tool("call_001", "96.0"),
                model.request(1).getLast(),
                "计算结果回填"
        );

        passed("计算器调用");
    }

    private static void testWeather() {
        ToolCall weather = new ToolCall(
                "call_weather",
                "get_weather",
                "{\"city\":\"北京\"}"
        );

        ScriptedChatModel model = new ScriptedChatModel(
                calls(weather),
                answer("演示天气为晴，26°。")
        );

        ToolCallAgent agent = new ToolCallAgent.Impl(model);

        agent.chat("查询北京天气");

        equal(
                Message.tool("call_weather", "晴，26°"),
                model.request(1).getLast(),
                "天气结果回填"
        );

        passed("天气工具调用");
    }

    private static void testMultipleToolsInOneRound() {
        ToolCall weather = new ToolCall(
                "call_001",
                "get_weather",
                "{\"city\":\"北京\"}"
        );

        ToolCall calculator = new ToolCall(
                "call_002",
                "calculator",
                "{\"expression\":\"12*8\"}"
        );

        ScriptedChatModel model = new ScriptedChatModel(
                calls(weather, calculator),
                answer("北京演示天气晴，26°，12乘以8等于96。")
        );

        ToolCallAgent agent = new ToolCallAgent.Impl(model);

        String result = agent.chat("查询北京天气，并计算12乘以8");

        equal(
                "北京演示天气晴，26°，12乘以8等于96。",
                result,
                "多工具最终回答"
        );

        equal(2, model.callCount(), "多工具模型调用次数");
        equal(5, model.request(1).size(), "多工具回填消息数量");

        equal(
                Message.assistantToolCalls(List.of(weather, calculator)),
                model.request(1).get(2),
                "完整工具申请"
        );

        equal(
                Message.tool("call_001", "晴，26°"),
                model.request(1).get(3),
                "天气工具调用编号"
        );

        equal(
                Message.tool("call_002", "96.0"),
                model.request(1).get(4),
                "计算器调用编号"
        );

        equal(
                List.of(
                        "input",
                        "tool_calls",
                        "action",
                        "observation",
                        "action",
                        "observation",
                        "final"
                ),
                agent.trace().stream()
                        .map(event -> String.valueOf(event.get("type")))
                        .toList(),
                "执行轨迹"
        );

        passed("同一轮调用多个工具");

        printTrace(agent);
        printRequests(model);
    }

    private static void testMultipleRounds() {
        ToolCall first = new ToolCall(
                "call_001",
                "calculator",
                "{\"expression\":\"12*8\"}"
        );

        ToolCall second = new ToolCall(
                "call_002",
                "calculator",
                "{\"expression\":\"96+4\"}"
        );

        ScriptedChatModel model = new ScriptedChatModel(
                calls(first),
                calls(second),
                answer("最终结果为100。")
        );

        ToolCallAgent agent = new ToolCallAgent.Impl(model);

        equal(
                "最终结果为100。",
                agent.chat("先算12乘以8，再加4"),
                "跨轮工具调用"
        );

        equal(3, model.callCount(), "跨轮模型调用次数");
        equal(6, model.request(2).size(), "第三轮消息数量");

        equal(
                Message.tool("call_001", "96.0"),
                model.request(2).get(3),
                "第一轮工具结果"
        );

        equal(
                Message.tool("call_002", "100.0"),
                model.request(2).getLast(),
                "第二轮工具结果"
        );

        passed("跨轮连续调用工具");
    }

    private static void testDivisionByZero() {
        ToolCall call = new ToolCall(
                "call_divide",
                "calculator",
                "{\"expression\":\"12/0\"}"
        );

        ScriptedChatModel model = new ScriptedChatModel(
                calls(call),
                answer("除数不能为0。")
        );

        ToolCallAgent agent = new ToolCallAgent.Impl(model);

        agent.chat("计算12除以0");

        equal(
                Message.tool("call_divide", "工具执行失败：除数不能为 0"),
                model.request(1).getLast(),
                "除零错误回填"
        );

        passed("除零错误处理");
    }

    private static void testMissingArgument() {
        ToolCall call = new ToolCall(
                "call_missing",
                "get_weather",
                "{}"
        );

        ScriptedChatModel model = new ScriptedChatModel(
                calls(call),
                answer("缺少城市名称。")
        );

        ToolCallAgent agent = new ToolCallAgent.Impl(model);

        agent.chat("查询天气");

        equal(
                Message.tool(
                        "call_missing",
                        "工具执行失败：缺少有效的字符串参数：city"
                ),
                model.request(1).getLast(),
                "缺失参数回填"
        );

        passed("缺少必填参数");
    }

    private static void testInvalidArguments() {
        ToolCall call = new ToolCall(
                "call_invalid",
                "calculator",
                "invalid json"
        );

        ScriptedChatModel model = new ScriptedChatModel(
                calls(call),
                answer("参数格式错误。")
        );

        ToolCallAgent agent = new ToolCallAgent.Impl(model);

        agent.chat("测试非法参数");

        Message result = model.request(1).getLast();

        equal("tool", result.role(), "错误结果角色");
        equal("call_invalid", result.toolCallId(), "错误结果编号");

        if (!result.content().startsWith("工具执行失败：")) {
            throw new AssertionError("非法参数没有正确返回错误信息");
        }

        passed("非法 JSON 参数");
    }

    private static void testUnknownTool() {
        ToolCall call = new ToolCall(
                "call_unknown",
                "unknown_tool",
                "{}"
        );

        ScriptedChatModel model = new ScriptedChatModel(
                calls(call),
                answer("没有该工具。")
        );

        ToolCallAgent agent = new ToolCallAgent.Impl(model);

        agent.chat("调用未知工具");

        equal(
                Message.tool("call_unknown", "未知工具：unknown_tool"),
                model.request(1).getLast(),
                "未知工具回填"
        );

        passed("未知工具处理");
    }

    private static void testMaxRounds() {
        List<ChatResponse> responses = new ArrayList<>();

        for (int i = 1; i <= 5; i++) {
            responses.add(calls(
                    new ToolCall(
                            "call_" + i,
                            "calculator",
                            "{\"expression\":\"1+1\"}"
                    )
            ));
        }

        ScriptedChatModel model = new ScriptedChatModel(
                responses.toArray(ChatResponse[]::new)
        );

        ToolCallAgent agent = new ToolCallAgent.Impl(model);

        equal(
                "已达最大模型调用轮数 5，循环终止。",
                agent.chat("测试无限循环"),
                "最大轮数限制"
        );

        equal(5, model.callCount(), "最大模型调用次数");
        equal("limit", agent.trace().getLast().get("type"), "终止轨迹");

        passed("最大轮数限制");
    }

    private static void testReset() {
        ScriptedChatModel model = new ScriptedChatModel(
                answer("测试完成。")
        );

        ToolCallAgent agent = new ToolCallAgent.Impl(model);

        agent.chat("测试重置");

        equal(2, agent.trace().size(), "重置前轨迹数量");

        agent.reset();

        equal(0, agent.trace().size(), "重置后轨迹数量");

        passed("重置执行轨迹");
    }

    private static ChatResponse calls(ToolCall... calls) {
        return new ChatResponse("", List.of(calls));
    }

    private static ChatResponse answer(String content) {
        return new ChatResponse(content, List.of());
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

    private static void printTrace(ToolCallAgent agent) {
        System.out.println();
        System.out.println("========== Agent 执行轨迹 ==========");

        for (Map<String, Object> event : agent.trace()) {
            System.out.println(
                    "[" + event.get("type") + "] "
                            + event.get("label")
                            + " —— "
                            + event.get("detail")
            );
        }
    }

    private static void printRequests(ScriptedChatModel model) {
        System.out.println();
        System.out.println("========== 模型请求历史 ==========");

        for (int i = 0; i < model.callCount(); i++) {
            System.out.println();
            System.out.println("第 " + (i + 1) + " 次模型请求");

            for (Message message : model.request(i)) {
                if ("system".equals(message.role())) {
                    System.out.println("system -> [系统提示词]");
                } else if (message.toolCalls() != null) {
                    System.out.println(
                            "assistant -> " + message.toolCalls()
                    );
                } else if ("tool".equals(message.role())) {
                    System.out.println(
                            "tool -> id=" + message.toolCallId()
                                    + "，结果=" + message.content()
                    );
                } else {
                    System.out.println(
                            message.role() + " -> " + message.content()
                    );
                }
            }
        }

        System.out.println();
    }

    private static final class ScriptedChatModel implements ChatModel {

        private final List<ChatResponse> responses;

        private final List<List<Message>> requests = new ArrayList<>();

        private final List<List<Map<String, Object>>> toolRequests =
                new ArrayList<>();

        private int index;

        private ScriptedChatModel(ChatResponse... responses) {
            this.responses = List.of(responses);
        }

        @Override
        public String chat(List<Message> messages) {
            throw new AssertionError("Step04 应使用支持工具调用的模型入口");
        }

        @Override
        public ChatResponse chat(
                List<Message> messages,
                List<Map<String, Object>> tools
        ) {
            if (index >= responses.size()) {
                throw new AssertionError("模型调用次数超过预期");
            }

            if (tools == null || tools.isEmpty()) {
                throw new AssertionError("模型请求缺少工具定义");
            }

            requests.add(List.copyOf(messages));
            toolRequests.add(List.copyOf(tools));

            return responses.get(index++);
        }

        private int callCount() {
            return requests.size();
        }

        private List<Message> request(int index) {
            return requests.get(index);
        }

        private List<Map<String, Object>> tools(int index) {
            return toolRequests.get(index);
        }
    }
}