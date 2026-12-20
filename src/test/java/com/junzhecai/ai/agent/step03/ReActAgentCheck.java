package com.junzhecai.ai.agent.step03;

import com.junzhecai.ai.llm.ChatModel;
import com.junzhecai.ai.llm.Message;

import java.util.ArrayList;
import java.util.List;
import java.util.Map;
import java.util.Objects;

public final class ReActAgentCheck {

    public static void main(String[] args) {
        testDirectAnswer();
        testCalculator();
        testWeather();
        testMultipleTools();
        testDivisionByZero();
        testInvalidExpression();
        testUnknownTool();
        testInvalidJson();
        testCodeFence();
        testMaxSteps();
        testReset();

        System.out.println();
        System.out.println("Step03 全部 11 项自测通过！");
    }

    /**
     * 无需调用工具时直接回答
     */
    private static void testDirectAnswer() {
        ScriptedChatModel model = new ScriptedChatModel(
                """
                        {"final":"你好，我是智能体。"}
                        """
        );

        ReActAgent agent = new ReActAgent.Impl(model);

        String answer = agent.chat("你好");

        assertEquals("你好，我是智能体。", answer, "直接回答");
        assertEquals(1, model.callCount(), "直接回答模型调用次数");
        assertEquals(2, model.request(0).size(), "初始消息数量");
        assertEquals("system", model.request(0).getFirst().role(), "系统消息角色");
        assertEquals(Message.user("你好"), model.request(0).getLast(), "用户消息");

        passed("直接回答");
    }

    /**
     * 计算器是否真正计算并回填结果
     */
    private static void testCalculator() {
        ScriptedChatModel model = new ScriptedChatModel(
                """
                        {"action":"calculator","action_input":"12*8"}
                        """,
                """
                        {"final":"12乘以8等于96。"}
                        """
        );

        ReActAgent agent = new ReActAgent.Impl(model);

        String answer = agent.chat("12乘以8等于多少？");

        assertEquals("12乘以8等于96。", answer, "计算结果");
        assertEquals(2, model.callCount(), "计算模型调用次数");
        assertEquals(4, model.request(1).size(), "计算后的消息数量");
        assertEquals(
                Message.assistant("{\"action\":\"calculator\",\"action_input\":\"12*8\"}"),
                model.request(1).get(2),
                "模型工具请求"
        );
        assertEquals(
                Message.user("Observation: 96.0"),
                model.request(1).getLast(),
                "计算工具回填结果"
        );

        assertEquals(
                List.of("input", "action", "observation", "final"),
                traceTypes(agent),
                "计算执行轨迹"
        );

        passed("调用计算器");
    }

    /**
     * 天气工具是否正确查询
     */
    private static void testWeather() {
        ScriptedChatModel model = new ScriptedChatModel(
                """
                        {"action":"get_weather","action_input":"北京"}
                        """,
                """
                        {"final":"北京天气晴，26°。"}
                        """
        );

        ReActAgent agent = new ReActAgent.Impl(model);

        String answer = agent.chat("北京天气怎么样？");

        assertEquals("北京天气晴，26°。", answer, "天气回答");
        assertEquals(2, model.callCount(), "天气模型调用次数");
        assertEquals(
                Message.user("Observation: 晴，26°"),
                model.request(1).getLast(),
                "天气工具回填结果"
        );

        passed("调用天气工具");
    }

    /**
     * 是否支持连续调用多个工具
     */
    private static void testMultipleTools() {
        ScriptedChatModel model = new ScriptedChatModel(
                """
                        {"action":"get_weather","action_input":"北京"}
                        """,
                """
                        {"action":"calculator","action_input":"12*8"}
                        """,
                """
                        {"final":"北京天气晴，26°，12乘以8等于96。"}
                        """
        );

        ReActAgent agent = new ReActAgent.Impl(model);

        String answer = agent.chat("查询北京天气，并计算12乘以8。");

        assertEquals(
                "北京天气晴，26°，12乘以8等于96。",
                answer,
                "连续工具调用最终回答"
        );

        assertEquals(3, model.callCount(), "连续工具调用模型次数");
        assertEquals(2, model.request(0).size(), "第一轮消息数量");
        assertEquals(4, model.request(1).size(), "第二轮消息数量");
        assertEquals(6, model.request(2).size(), "第三轮消息数量");

        assertEquals(
                Message.user("Observation: 晴，26°"),
                model.request(2).get(3),
                "保留第一次工具结果"
        );

        assertEquals(
                Message.user("Observation: 96.0"),
                model.request(2).getLast(),
                "保留第二次工具结果"
        );

        assertEquals(
                List.of(
                        "input",
                        "action",
                        "observation",
                        "action",
                        "observation",
                        "final"
                ),
                traceTypes(agent),
                "连续工具调用轨迹"
        );

        passed("连续调用多个工具");

        printTrace(agent);
        printRequests(model);
    }

    /**
     * 除0异常能否反馈给模型
     */
    private static void testDivisionByZero() {
        ScriptedChatModel model = new ScriptedChatModel(
                """
                        {"action":"calculator","action_input":"12/0"}
                        """,
                """
                        {"final":"除数不能为0。"}
                        """
        );

        ReActAgent agent = new ReActAgent.Impl(model);

        String answer = agent.chat("12除以0等于多少？");

        assertEquals("除数不能为0。", answer, "除零最终回答");
        assertEquals(
                Message.user("Observation: 工具执行失败：除数不能为 0"),
                model.request(1).getLast(),
                "除零错误回填"
        );

        passed("除零异常处理");
    }

    /**
     * 非法算式处理
     */
    private static void testInvalidExpression() {
        ScriptedChatModel model = new ScriptedChatModel(
                """
                        {"action":"calculator","action_input":"abc"}
                        """,
                """
                        {"final":"算式格式不正确。"}
                        """
        );

        ReActAgent agent = new ReActAgent.Impl(model);

        String answer = agent.chat("计算abc");

        assertEquals("算式格式不正确。", answer, "非法算式回答");
        assertEquals(
                Message.user("Observation: 工具执行失败：无法解析表达式"),
                model.request(1).getLast(),
                "非法算式错误回填"
        );

        passed("非法算式处理");
    }

    /**
     * 未知工具处理
     */
    private static void testUnknownTool() {
        ScriptedChatModel model = new ScriptedChatModel(
                """
                        {"action":"unknown_tool","action_input":"test"}
                        """,
                """
                        {"final":"当前没有这个工具。"}
                        """
        );

        ReActAgent agent = new ReActAgent.Impl(model);

        String answer = agent.chat("调用一个不存在的工具");

        assertEquals("当前没有这个工具。", answer, "未知工具回答");
        assertEquals(
                Message.user("Observation: 未知工具：unknown_tool"),
                model.request(1).getLast(),
                "未知工具回填"
        );

        passed("未知工具处理");
    }

    /**
     * 模型返回非法 JSON
     */
    private static void testInvalidJson() {
        ScriptedChatModel model = new ScriptedChatModel(
                "这是一段普通文本"
        );

        ReActAgent agent = new ReActAgent.Impl(model);

        String answer = agent.chat("测试错误格式");

        assertEquals("模型未按约定返回 JSON。", answer, "错误格式回答");
        assertEquals(1, model.callCount(), "错误格式调用次数");
        assertEquals(List.of("input", "error"), traceTypes(agent), "错误格式轨迹");

        passed("非法 JSON 处理");
    }

    /**
     * Markdown 代码块处理
     */
    private static void testCodeFence() {
        ScriptedChatModel model = new ScriptedChatModel(
                """
                        ```json
                        {"final":"代码块解析成功。"}
                        ```
                        """
        );

        ReActAgent agent = new ReActAgent.Impl(model);

        String answer = agent.chat("测试 Markdown 格式");

        assertEquals("代码块解析成功。", answer, "代码块解析");

        passed("Markdown 代码块处理");
    }

    /**
     * 是否能够阻止无限循环
     */
    private static void testMaxSteps() {
        String action = """
                {"action":"calculator","action_input":"1+1"}
                """;

        ScriptedChatModel model = new ScriptedChatModel(
                action,
                action,
                action,
                action,
                action
        );

        ReActAgent agent = new ReActAgent.Impl(model);

        String answer = agent.chat("测试无限循环");

        assertEquals("已达最大步数 5，循环终止。", answer, "最大步数回答");
        assertEquals(5, model.callCount(), "最大模型调用次数");
        assertEquals("limit", agent.trace().getLast().get("type"), "终止轨迹");

        passed("最大步数限制");
    }

    /**
     * 执行轨迹能否清空
     */
    private static void testReset() {
        ScriptedChatModel model = new ScriptedChatModel(
                """
                        {"final":"测试完成。"}
                        """
        );

        ReActAgent agent = new ReActAgent.Impl(model);

        agent.chat("测试重置");

        assertEquals(2, agent.trace().size(), "重置前轨迹数量");

        agent.reset();

        assertEquals(0, agent.trace().size(), "重置后轨迹数量");

        passed("重置执行轨迹");
    }

    private static List<String> traceTypes(ReActAgent agent) {
        return agent.trace().stream()
                .map(event -> String.valueOf(event.get("type")))
                .toList();
    }

    private static void printTrace(ReActAgent agent) {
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
                String content = "system".equals(message.role())
                        ? "[系统提示词]"
                        : message.content();

                System.out.println(message.role() + " -> " + content);
            }
        }

        System.out.println();
    }

    private static void passed(String testName) {
        System.out.println("[通过] " + testName);
    }

    private static void assertEquals(Object expected, Object actual, String field) {
        if (!Objects.equals(expected, actual)) {
            throw new AssertionError(
                    field + " 不匹配，期望=" + expected + "，实际=" + actual
            );
        }
    }

    private static final class ScriptedChatModel implements ChatModel {

        private final List<String> responses;

        private final List<List<Message>> requests = new ArrayList<>();

        private int index;

        private ScriptedChatModel(String... responses) {
            this.responses = List.of(responses);
        }

        @Override
        public String chat(List<Message> messages) {
            if (index >= responses.size()) {
                throw new AssertionError("模型调用次数超过预期，可能出现了异常循环");
            }

            requests.add(List.copyOf(messages));

            return responses.get(index++);
        }

        private int callCount() {
            return requests.size();
        }

        private List<Message> request(int index) {
            return requests.get(index);
        }
    }
}