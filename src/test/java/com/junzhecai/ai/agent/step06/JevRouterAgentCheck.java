package com.junzhecai.ai.agent.step06;

import com.junzhecai.ai.llm.ChatModel;
import com.junzhecai.ai.llm.DecisionModel;

import java.util.Map;
import java.util.Objects;
import java.util.concurrent.atomic.AtomicInteger;

public final class JevRouterAgentCheck {

    public static void main(String[] args) {
        testHighConfidenceWeather();
        testHighConfidenceMath();
        testHighConfidenceChat();
        testThresholdBoundary();
        testLowConfidence();
        testMissingDecisionModel();
        testDecisionFailure();
        testInvalidChoice();
        testInvalidConfidence();
        testNullDecision();

        System.out.println();
        System.out.println("Step06+ 决策路由全部10项自测通过！");
    }

    private static void testHighConfidenceWeather() {
        DecisionModel decision = decision("weather", 0.98);

        JevRouterAgent agent = new JevRouterAgent.Impl(
                unexpectedChatModel(),
                decision
        );

        String answer = agent.chat("北京天气怎么样？");

        equal("北京的演示天气：晴，26°。", answer, "高置信度天气查询");

        check(hasEvent(agent, "accepted"), "没有接受决策结果");
        check(!hasEvent(agent, "fallback"), "不应该触发回退");

        passed("高置信度天气路由");

        printTrace(agent);
    }

    private static void testHighConfidenceMath() {
        JevRouterAgent agent = new JevRouterAgent.Impl(
                unexpectedChatModel(),
                decision("math", 0.95)
        );

        equal(
                "计算结果：96。",
                agent.chat("计算12*8"),
                "高置信度数学路由"
        );

        passed("高置信度数学路由");
    }

    private static void testHighConfidenceChat() {
        AtomicInteger calls = new AtomicInteger();

        ChatModel model = messages -> {
            calls.incrementAndGet();

            if (!messages.getFirst().content().contains("聊天助手")) {
                throw new AssertionError("高置信度决策后不应再次进行分类");
            }

            return "你好，我是智能助手。";
        };

        JevRouterAgent agent = new JevRouterAgent.Impl(
                model,
                decision("chat", 0.92)
        );

        equal(
                "你好，我是智能助手。",
                agent.chat("你好"),
                "高置信度聊天回答"
        );

        equal(1, calls.get(), "普通对话模型调用次数");

        passed("高置信度普通聊天");
    }

    private static void testThresholdBoundary() {
        JevRouterAgent agent = new JevRouterAgent.Impl(
                unexpectedChatModel(),
                decision("math", 0.75)
        );

        equal(
                "计算结果：4。",
                agent.chat("2+2"),
                "置信度边界"
        );

        check(hasEvent(agent, "accepted"), "边界值没有被接受");

        passed("置信度阈值边界");
    }

    private static void testLowConfidence() {
        AtomicInteger calls = new AtomicInteger();

        ChatModel model = messages -> {
            calls.incrementAndGet();

            return "{\"intent\":\"math\"}";
        };

        JevRouterAgent agent = new JevRouterAgent.Impl(
                model,
                decision("weather", 0.55)
        );

        equal(
                "计算结果：96。",
                agent.chat("计算12乘以8"),
                "低置信度回退结果"
        );

        equal(1, calls.get(), "回退模型调用次数");

        check(hasEvent(agent, "fallback"), "没有触发低置信度回退");
        check(hasEvent(agent, "llm"), "没有使用聊天模型重新分类");

        passed("低置信度回退");

        printTrace(agent);
    }

    private static void testMissingDecisionModel() {
        ChatModel model = messages -> "{\"intent\":\"weather\"}";

        JevRouterAgent agent = new JevRouterAgent.Impl(
                model,
                null
        );

        equal(
                "上海的演示天气：多云，28°。",
                agent.chat("上海天气怎么样？"),
                "未配置决策模型"
        );

        check(hasEvent(agent, "fallback"), "缺少未配置回退事件");

        passed("未配置决策模型回退");
    }

    private static void testDecisionFailure() {
        DecisionModel broken = (state, name, instructions, criteria) -> {
            throw new IllegalStateException("模拟决策服务超时");
        };

        ChatModel model = messages -> "{\"intent\":\"math\"}";

        JevRouterAgent agent = new JevRouterAgent.Impl(
                model,
                broken
        );

        equal(
                "计算结果：20。",
                agent.chat("10+10"),
                "决策模型异常回退"
        );

        check(hasEvent(agent, "fallback"), "决策模型异常没有回退");

        passed("决策模型异常回退");
    }

    private static void testInvalidChoice() {
        ChatModel model = messages -> "{\"intent\":\"math\"}";

        JevRouterAgent agent = new JevRouterAgent.Impl(
                model,
                decision("unknown", 0.99)
        );

        equal(
                "计算结果：25。",
                agent.chat("5*5"),
                "非法分类回退"
        );

        check(hasEvent(agent, "fallback"), "未知分类未回退");

        passed("非法决策分类");
    }

    private static void testInvalidConfidence() {
        ChatModel model = messages -> "{\"intent\":\"math\"}";

        JevRouterAgent agent = new JevRouterAgent.Impl(
                model,
                decision("weather", Double.NaN)
        );

        equal(
                "计算结果：9。",
                agent.chat("3*3"),
                "非法置信度回退"
        );

        check(hasEvent(agent, "fallback"), "非法置信度未回退");

        passed("非法置信度处理");
    }

    private static void testNullDecision() {
        DecisionModel empty = (state, name, instructions, criteria) -> null;

        ChatModel model = messages -> "{\"intent\":\"math\"}";

        JevRouterAgent agent = new JevRouterAgent.Impl(
                model,
                empty
        );

        equal(
                "计算结果：8。",
                agent.chat("4*2"),
                "空决策回退"
        );

        check(hasEvent(agent, "fallback"), "空决策未回退");

        passed("空决策结果处理");
    }

    private static DecisionModel decision(String choice, double confidence) {
        return (state, name, instructions, criteria) -> {
            equal("intent", name, "决策问题名称");

            check(criteria.containsKey("weather"), "缺少天气选项");
            check(criteria.containsKey("math"), "缺少计算选项");
            check(criteria.containsKey("chat"), "缺少聊天选项");

            return new DecisionModel.Decision(
                    choice,
                    confidence,
                    Map.of()
            );
        };
    }

    private static ChatModel unexpectedChatModel() {
        return messages -> {
            throw new AssertionError("当前路径不应调用聊天模型");
        };
    }

    private static boolean hasEvent(JevRouterAgent agent, String type) {
        return agent.trace().stream()
                .anyMatch(event -> type.equals(event.get("type")));
    }

    private static void printTrace(JevRouterAgent agent) {
        System.out.println();

        for (var event : agent.trace()) {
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
}