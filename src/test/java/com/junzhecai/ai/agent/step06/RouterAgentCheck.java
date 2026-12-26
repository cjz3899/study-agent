package com.junzhecai.ai.agent.step06;

import com.junzhecai.ai.llm.ChatModel;
import com.junzhecai.ai.llm.DecisionModel;
import com.junzhecai.ai.llm.Message;

import java.util.ArrayList;
import java.util.List;
import java.util.Map;
import java.util.Objects;

public final class RouterAgentCheck {

    private static final String WEATHER = "{\"intent\":\"weather\"}";
    private static final String MATH = "{\"intent\":\"math\"}";
    private static final String CHAT = "{\"intent\":\"chat\"}";

    public static void main(String[] args) {
        testEmptyInput();
        testWeather();
        testMissingCity();
        testMultipleCities();
        testMath();
        testDivisionByZero();
        testInvalidExpression();
        testMultipleExpressions();
        testChat();
        testCodeFence();
        testJudgeFallback();
        testReset();
        testMissingDecisionModel();
        testDecisionFailure();
        testNullDecision();
        testInvalidDecision();
        testLowConfidence();
        testAcceptedMath();
        testAcceptedWeather();
        testAcceptedChat();
        testNullProbabilities();

        System.out.println();
        System.out.println("Step06 全部 21 项自测通过！");
    }

    private static void testEmptyInput() {
        ScriptedChatModel model = new ScriptedChatModel();
        RouterAgent agent = new RouterAgent.Impl(model);

        equal("请输入有效的问题。", agent.chat(null), "空值输入");
        equal(List.of("error"), traceTypes(agent), "空值输入轨迹");
        equal("请输入有效的问题。", agent.chat("   "), "空白输入");
        equal(List.of("error"), traceTypes(agent), "空白输入轨迹");
        equal(0, model.callCount(), "空输入不应调用模型");

        passed("空输入处理");
    }

    private static void testWeather() {
        ScriptedChatModel model = new ScriptedChatModel(WEATHER, WEATHER);
        RouterAgent agent = new RouterAgent.Impl(model);

        equal("北京的演示天气：晴，26°。", agent.chat("北京天气怎么样？"), "北京天气");
        equal(1, model.callCount(), "天气查询模型调用次数");
        equal(
                List.of("input", "llm", "route", "weather", "final"),
                traceTypes(agent),
                "天气查询轨迹"
        );
        equal("WEATHER", agent.trace().get(2).get("detail"), "天气路由");
        equal("杭州的演示天气：未收录城市杭州数据。", agent.chat("杭州天气"), "未收录的天气数据");

        passed("单个城市天气查询");
    }

    private static void testMissingCity() {
        RouterAgent agent = new RouterAgent.Impl(new ScriptedChatModel(WEATHER));

        equal(
                "请提供要查询的城市名称，例如北京或上海。",
                agent.chat("今天天气怎么样？"),
                "缺少城市提示"
        );

        passed("缺少城市名称");
    }

    private static void testMultipleCities() {
        RouterAgent agent = new RouterAgent.Impl(new ScriptedChatModel(WEATHER));

        equal(
                "当前演示一次支持查询一个城市，请指定其中一个城市。",
                agent.chat("查询北京和上海的天气"),
                "多个城市提示"
        );

        passed("多个城市处理");
    }

    private static void testMath() {
        checkMath("12+8", "20");
        checkMath("12-8", "4");
        checkMath("12*8", "96");
        checkMath("12/8", "1.5");
        checkMath("-1.5加上2", "0.5");
        checkMath("8减去12", "-4");
        checkMath("计算12乘以8", "96");
        checkMath("12除以3等于多少？", "4");
        checkMath("12 × 8", "96");
        checkMath("12 ÷ 3", "4");

        passed("四则运算与中文运算符");
    }

    private static void testDivisionByZero() {
        checkMath("12除以0", "除数不能为0");

        passed("除零处理");
    }

    private static void testInvalidExpression() {
        checkMath("计算abc", "未识别到有效算式");

        passed("无法识别的算式");
    }

    private static void testMultipleExpressions() {
        checkMath("1+2*3", "当前只支持一个包含两个数字的四则运算");
        checkMath("计算1+2，再算3+4", "当前只支持一个包含两个数字的四则运算");

        passed("连续运算与多个算式");
    }

    private static void checkMath(String input, String expected) {
        ScriptedChatModel model = new ScriptedChatModel(MATH);
        RouterAgent agent = new RouterAgent.Impl(model);

        equal("计算结果：" + expected + "。", agent.chat(input), input);
        equal(1, model.callCount(), input + " 模型调用次数");
        equal(List.of("input", "llm", "route", "math", "final"), traceTypes(agent), input);
        equal(expected, agent.trace().get(3).get("detail"), input + " 计算轨迹");
    }

    private static void testChat() {
        ScriptedChatModel model = new ScriptedChatModel(CHAT, "你好，我是智能体。");
        RouterAgent agent = new RouterAgent.Impl(model);

        String answer = agent.chat("你好");

        equal("你好，我是智能体。", answer, "普通对话回答");
        equal(2, model.callCount(), "普通对话模型调用次数");
        equal(Message.user("你好"), model.request(0).getLast(), "意图识别输入");
        equal(Message.user("你好"), model.request(1).getLast(), "普通对话输入");
        check(model.request(0).getFirst().content().contains("意图识别路由器"), "缺少路由提示词");
        check(model.request(1).getFirst().content().contains("中文聊天助手"), "缺少聊天提示词");
        equal(List.of("input", "llm", "route", "chat", "final"), traceTypes(agent), "对话轨迹");
        equal(answer, agent.trace().getLast().get("detail"), "最终回答轨迹");

        passed("普通对话");

        printRequests(model);
        printTrace(agent);
    }

    private static void testCodeFence() {
        ScriptedChatModel model = new ScriptedChatModel(
                """
                        ```json
                        {"intent":"math"}
                        ```
                        """
        );
        RouterAgent agent = new RouterAgent.Impl(model);

        equal("计算结果：96。", agent.chat("12*8"), "代码块中的意图");

        passed("Markdown 代码块处理");
    }

    private static void testJudgeFallback() {
        checkJudgeFallback("非法 JSON", "意图 JSON 解析失败");
        checkJudgeFallback("{\"intent\":\"unknown\"}", "无法识别意图字段");
        checkJudgeFallback("   ", "意图识别结果为空");

        passed("意图识别失败后回退到普通对话");
    }

    private static void checkJudgeFallback(String response, String reason) {
        ScriptedChatModel model = new ScriptedChatModel(response, "你好。");
        RouterAgent agent = new RouterAgent.Impl(model);

        equal("你好。", agent.chat("你好"), reason);
        equal(2, model.callCount(), "回退后模型调用次数");
        equal(
                List.of("input", "fallback", "route", "chat", "final"),
                traceTypes(agent),
                "对话回退轨迹"
        );
        equal(reason, agent.trace().get(1).get("label"), "对话回退原因");
        equal("CHAT", agent.trace().get(2).get("detail"), "回退后的意图");
    }

    private static void testReset() {
        RouterAgent agent = new RouterAgent.Impl(new ScriptedChatModel(MATH));

        agent.chat("1+1");
        equal(5, agent.trace().size(), "重置前轨迹数量");

        agent.reset();
        equal(0, agent.trace().size(), "重置后轨迹数量");

        passed("重置执行轨迹");
    }

    private static void testMissingDecisionModel() {
        checkDecisionFallback(null, "未配置决策模型", false);

        passed("未配置决策模型时回退");
    }

    private static void testDecisionFailure() {
        DecisionModel model = (state, name, instructions, criteria) -> {
            throw new IllegalStateException("模拟决策模型调用失败");
        };

        checkDecisionFallback(model, "决策模型调用失败", false);

        passed("决策模型调用异常时回退");
    }

    private static void testNullDecision() {
        checkDecisionFallback(
                (state, name, instructions, criteria) -> null,
                "决策模型没有返回结果",
                false
        );

        passed("决策模型返回空值时回退");
    }

    private static void testInvalidDecision() {
        checkDecisionFallback(decision("unknown", 0.99), "决策结果无效", true);

        for (double confidence : List.of(-0.1, 1.1, Double.NaN, Double.POSITIVE_INFINITY)) {
            checkDecisionFallback(decision("weather", confidence), "决策结果无效", true);
        }

        passed("未知决策意图与非法置信度");
    }

    private static void testLowConfidence() {
        double confidence = Math.nextDown(JevRouterAgent.CONFIDENCE_GATE);

        checkDecisionFallback(
                decision("weather", confidence),
                "决策置信度不足，" + confidence + " < " + JevRouterAgent.CONFIDENCE_GATE,
                true
        );

        passed("置信度低于阈值时回退");
    }

    private static void checkDecisionFallback(DecisionModel decisionModel, String reason, boolean hasDecision) {
        ScriptedChatModel model = new ScriptedChatModel(MATH);
        JevRouterAgent agent = new JevRouterAgent.Impl(model, decisionModel);

        equal("计算结果：96。", agent.chat("12*8"), reason);
        equal(1, model.callCount(), "回退后意图识别次数");
        equal(Message.user("12*8"), model.request(0).getLast(), "回退后意图识别输入");
        equal(
                hasDecision
                        ? List.of("input", "decision", "fallback", "llm", "route", "math", "final")
                        : List.of("input", "fallback", "llm", "route", "math", "final"),
                traceTypes(agent),
                "决策回退轨迹"
        );
        equal(reason, agent.trace().get(hasDecision ? 2 : 1).get("label"), "决策回退原因");
    }

    private static void testAcceptedMath() {
        ScriptedChatModel model = new ScriptedChatModel();
        DecisionModel decisionModel = (state, name, instructions, criteria) -> {
            equal("12*8", state, "决策输入");
            equal("intent", name, "决策问题名称");
            equal(RouterAgent.Impl.CRITERIA, criteria, "意图选项");
            return new DecisionModel.Decision("math", JevRouterAgent.CONFIDENCE_GATE, Map.of());
        };
        JevRouterAgent agent = new JevRouterAgent.Impl(model, decisionModel);

        equal("计算结果：96。", agent.chat("12*8"), "阈值处的计算结果");
        equal(0, model.callCount(), "接受数学意图后不应调用聊天模型");
        equal(
                List.of("input", "decision", "accepted", "route", "math", "final"),
                traceTypes(agent),
                "接受数学意图轨迹"
        );

        passed("置信度等于阈值时接受数学意图");
    }

    private static void testAcceptedWeather() {
        ScriptedChatModel model = new ScriptedChatModel();
        JevRouterAgent agent = new JevRouterAgent.Impl(model, decision("weather", 0.95));

        equal("上海的演示天气：多云，28°。", agent.chat("上海天气"), "决策模型天气路由");
        equal(0, model.callCount(), "接受天气意图后不应调用聊天模型");
        equal(
                List.of("input", "decision", "accepted", "route", "weather", "final"),
                traceTypes(agent),
                "接受天气意图轨迹"
        );

        passed("高置信度天气查询");
    }

    private static void testAcceptedChat() {
        ScriptedChatModel model = new ScriptedChatModel("你好。");
        JevRouterAgent agent = new JevRouterAgent.Impl(model, decision("chat", 1.0));

        equal("你好。", agent.chat("你好"), "决策模型普通对话");
        equal(1, model.callCount(), "仅调用聊天模型生成回答");
        check(model.request(0).getFirst().content().contains("中文聊天助手"), "未直接生成聊天回答");
        equal(Message.user("你好"), model.request(0).getLast(), "聊天输入");
        equal(
                List.of("input", "decision", "accepted", "route", "chat", "final"),
                traceTypes(agent),
                "接受普通对话意图轨迹"
        );

        passed("高置信度普通对话");
    }

    private static void testNullProbabilities() {
        DecisionModel.Decision decision = new DecisionModel.Decision("chat", 1.0, null);

        equal(Map.of(), decision.probabilities(), "空概率分布");

        passed("概率分布为空时使用空映射");
    }

    private static DecisionModel decision(String intent, double confidence) {
        return (state, name, instructions, criteria) ->
                new DecisionModel.Decision(intent, confidence, Map.of());
    }

    private static List<String> traceTypes(RouterAgent agent) {
        return agent.trace().stream()
                .map(event -> String.valueOf(event.get("type")))
                .toList();
    }

    private static void printRequests(ScriptedChatModel model) {
        System.out.println();
        System.out.println("========== 模型上下文变化 ==========");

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

    private static void printTrace(RouterAgent agent) {
        System.out.println("========== 最近一次执行轨迹 ==========");

        for (Map<String, Object> event : agent.trace()) {
            System.out.println(
                    "[" + event.get("type") + "] "
                            + event.get("label")
                            + " —— "
                            + event.get("detail")
            );
        }

        System.out.println();
    }

    private static void equal(Object expected, Object actual, String field) {
        if (!Objects.equals(expected, actual)) {
            throw new AssertionError(
                    field + " 不匹配，期望=" + expected + "，实际=" + actual
            );
        }
    }

    private static void check(boolean condition, String message) {
        if (!condition) {
            throw new AssertionError(message);
        }
    }

    private static void passed(String name) {
        System.out.println("[通过] " + name);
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
                throw new AssertionError("模型调用次数超过预期");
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