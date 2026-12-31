package com.junzhecai.ai.agent.step07;

import com.junzhecai.ai.llm.ChatModel;
import com.junzhecai.ai.llm.Message;

import java.util.ArrayList;
import java.util.List;
import java.util.Objects;

public final class RagAgentCheck {

    private static final List<RagAgent.Document> KNOWLEDGE = List.of(
            new RagAgent.Document(
                    1,
                    "退款流程",
                    "用户提交退款申请后，由客服审核。"
            ),
            new RagAgent.Document(
                    2,
                    "订单查询",
                    "用户可以通过订单编号查询物流状态。"
            ),
            new RagAgent.Document(
                    3,
                    "退款说明",
                    "退款需要经过财务审核。"
            ),
            new RagAgent.Document(
                    4,
                    "技术架构",
                    "学习项目使用Java 21开发。"
            )
    );

    public static void main(String[] args) {
        testExactMatch();
        testPartialMatch();
        testRanking();
        testTopK();
        testThreshold();
        testCaseInsensitive();
        testPunctuation();
        testDuplicateGrams();
        testNoKnowledge();
        testContextInjection();
        testDefaultKnowledge();
        testEmptyInput();
        testSingleCharacter();
        testDuplicateDocumentId();
        testReset();

        System.out.println();
        System.out.println("Step07 全部15项自测通过！");
    }

    private static void testExactMatch() {
        RagAgent.Impl agent = createAgent(2, 0.2);

        List<RagAgent.Hit> hits = agent.retrieve("退款流程");

        equal(1, hits.getFirst().document().id(), "完全匹配文档");

        closeTo(1.0, hits.getFirst().score(), "完全匹配分数");

        passed("完全匹配");
    }

    private static void testPartialMatch() {
        List<RagAgent.Document> knowledge = List.of(
                new RagAgent.Document(
                        1,
                        "业务规则",
                        "退款申请"
                )
        );

        RagAgent.Impl agent = new RagAgent.Impl(
                unexpectedModel(),
                knowledge,
                2,
                0.0
        );

        List<RagAgent.Hit> hits = agent.retrieve("退款流程");

        equal(1, hits.size(), "部分匹配数量");

        closeTo(
                1.0 / 3.0,
                hits.getFirst().score(),
                "部分匹配分数"
        );

        passed("部分匹配与相似度计算");
    }

    private static void testRanking() {
        RagAgent.Impl agent = createAgent(4, 0.2);

        List<RagAgent.Hit> hits = agent.retrieve("退款流程");

        equal(2, hits.size(), "检索结果数量");

        equal(1, hits.get(0).document().id(), "第一条文档");

        equal(3, hits.get(1).document().id(), "第二条文档");

        check(
                hits.get(0).score() > hits.get(1).score(),
                "召回结果没有按分数降序排列"
        );

        passed("相关性排序");

        printHits(hits);
    }

    private static void testTopK() {
        RagAgent.Impl agent = createAgent(1, 0.2);

        List<RagAgent.Hit> hits = agent.retrieve("退款流程");

        equal(1, hits.size(), "Top-K 限制");

        equal(1, hits.getFirst().document().id(), "最高分文档");

        passed("Top-K 限制");
    }

    private static void testThreshold() {
        RagAgent.Impl agent = createAgent(4, 0.5);

        List<RagAgent.Hit> hits = agent.retrieve("退款流程");

        equal(1, hits.size(), "最低分数过滤");

        equal(1, hits.getFirst().document().id(), "阈值过滤结果");

        passed("最低相关性阈值");
    }

    private static void testCaseInsensitive() {
        RagAgent.Impl agent = createAgent(2, 0.2);

        List<RagAgent.Hit> hits = agent.retrieve("JAVA");

        equal(4, hits.getFirst().document().id(), "英文大小写匹配");

        closeTo(1.0, hits.getFirst().score(), "英文大小写分数");

        passed("英文大小写归一化");
    }

    private static void testPunctuation() {
        RagAgent.Impl agent = createAgent(2, 0.2);

        List<RagAgent.Hit> hits = agent.retrieve("退 款，流 程？");

        equal(1, hits.getFirst().document().id(), "标点归一化");

        closeTo(1.0, hits.getFirst().score(), "标点归一化分数");

        passed("空格和标点归一化");
    }

    private static void testDuplicateGrams() {
        List<RagAgent.Document> knowledge = List.of(
                new RagAgent.Document(
                        1,
                        "示例",
                        "哈哈"
                )
        );

        RagAgent.Impl agent = new RagAgent.Impl(
                unexpectedModel(),
                knowledge,
                1,
                0.0
        );

        List<RagAgent.Hit> hits = agent.retrieve("哈哈哈哈好");

        closeTo(
                0.5,
                hits.getFirst().score(),
                "重复二元组去重"
        );

        passed("重复二元组去重");
    }

    private static void testNoKnowledge() {
        RagAgent.Impl agent = createAgent(2, 0.2);

        String answer = agent.chat("宇宙黑洞");

        equal(
                "知识库中暂无相关内容。",
                answer,
                "无相关知识"
        );

        check(
                hasEvent(agent, "fallback"),
                "没有记录无知识回退事件"
        );

        passed("无命中时跳过模型调用");
    }

    private static void testContextInjection() {
        CapturingChatModel model = new CapturingChatModel(
                "用户提交退款申请后，由客服审核。[1]"
        );

        RagAgent.Impl agent = new RagAgent.Impl(
                model,
                KNOWLEDGE,
                2,
                0.2
        );

        String answer = agent.chat("退款流程");

        equal(
                "用户提交退款申请后，由客服审核。[1]",
                answer,
                "最终回答"
        );

        equal(1, model.callCount(), "模型调用次数");

        List<Message> request = model.request(0);

        equal(3, request.size(), "上下文消息数量");

        equal("system", request.getFirst().role(), "系统消息角色");

        check(
                request.getFirst().content().contains("参考资料"),
                "系统提示词缺少参考资料规则"
        );

        Message references = request.get(1);

        equal("user", references.role(), "参考资料角色");

        check(
                references.content().contains("【参考资料】"),
                "缺少参考资料标题"
        );

        check(
                references.content().contains("[1] 退款流程"),
                "没有注入第一条知识"
        );

        check(
                references.content().contains("[3] 退款说明"),
                "没有注入第二条相关知识"
        );

        check(
                !references.content().contains("[2] 订单查询"),
                "注入了无关的订单知识"
        );

        check(
                !references.content().contains("[4] 技术架构"),
                "注入了无关的技术知识"
        );

        equal(
                Message.user("退款流程"),
                request.getLast(),
                "当前用户问题"
        );

        equal(
                List.of(
                        "input",
                        "retrieve",
                        "hit",
                        "hit",
                        "context",
                        "final"
                ),
                agent.trace().stream()
                        .map(event -> String.valueOf(event.get("type")))
                        .toList(),
                "RAG执行轨迹"
        );

        passed("上下文注入与来源编号");

        printContext(request);
        printTrace(agent);
    }

    private static void testDefaultKnowledge() {
        CapturingChatModel model = new CapturingChatModel(
                "RAG 是检索增强生成。[7]"
        );

        RagAgent.Impl agent = new RagAgent.Impl(model);

        List<RagAgent.Hit> hits = agent.retrieve("RAG 是什么？");

        equal(
                7,
                hits.getFirst().document().id(),
                "默认知识库RAG文档"
        );

        agent.chat("RAG 是什么？");

        String references = model.request(0).get(1).content();

        check(
                references.contains("[7] RAG 检索增强生成"),
                "默认知识库资料未注入"
        );

        passed("默认项目知识库");
    }

    private static void testEmptyInput() {
        RagAgent.Impl agent = createAgent(2, 0.2);

        equal(
                "请输入有效的问题。",
                agent.chat("  "),
                "空输入"
        );

        equal(
                "请输入有效的问题。",
                agent.chat(null),
                "null输入"
        );

        passed("空输入处理");
    }

    private static void testSingleCharacter() {
        RagAgent.Impl agent = createAgent(2, 0.2);

        equal(
                0,
                agent.retrieve("退").size(),
                "单字符无法形成二元组"
        );

        equal(
                "知识库中暂无相关内容。",
                agent.chat("退"),
                "单字符问题回退"
        );

        passed("单字符查询");
    }

    private static void testDuplicateDocumentId() {
        List<RagAgent.Document> knowledge = List.of(
                new RagAgent.Document(1, "文档一", "第一条知识"),
                new RagAgent.Document(1, "文档二", "第二条知识")
        );

        try {
            new RagAgent.Impl(
                    unexpectedModel(),
                    knowledge,
                    2,
                    0.2
            );

            throw new AssertionError("应该拒绝重复文档编号");

        } catch (IllegalArgumentException e) {
            check(
                    e.getMessage().contains("编号重复"),
                    "重复编号异常信息不正确"
            );
        }

        passed("文档编号唯一性");
    }

    private static void testReset() {
        CapturingChatModel model = new CapturingChatModel(
                "退款申请由客服审核。[1]"
        );

        RagAgent.Impl agent = new RagAgent.Impl(
                model,
                KNOWLEDGE,
                2,
                0.2
        );

        agent.chat("退款流程");

        check(!agent.trace().isEmpty(), "执行轨迹为空");

        agent.reset();

        equal(0, agent.trace().size(), "重置后的轨迹数量");

        check(
                !agent.retrieve("退款流程").isEmpty(),
                "重置后知识库丢失"
        );

        passed("重置轨迹并保留知识库");
    }

    private static RagAgent.Impl createAgent(int topK, double minScore) {
        return new RagAgent.Impl(
                unexpectedModel(),
                KNOWLEDGE,
                topK,
                minScore
        );
    }

    private static ChatModel unexpectedModel() {
        return messages -> {
            throw new AssertionError("当前测试不应该调用模型");
        };
    }

    private static boolean hasEvent(RagAgent agent, String type) {
        return agent.trace().stream()
                .anyMatch(event -> type.equals(event.get("type")));
    }

    private static void printHits(List<RagAgent.Hit> hits) {
        System.out.println();
        System.out.println("========== 知识库检索结果 ==========");

        for (RagAgent.Hit hit : hits) {
            System.out.printf(
                    java.util.Locale.ROOT,
                    "[%d] %s，相关性分数=%.4f%n",
                    hit.document().id(),
                    hit.document().title(),
                    hit.score()
            );
        }

        System.out.println();
    }

    private static void printContext(List<Message> messages) {
        System.out.println();
        System.out.println("========== 模型请求上下文 ==========");

        for (Message message : messages) {
            String content = "system".equals(message.role())
                    ? "[知识库系统提示词]"
                    : message.content();

            System.out.println(message.role() + " -> " + content);
        }

        System.out.println();
    }

    private static void printTrace(RagAgent agent) {
        System.out.println("========== Agent 执行轨迹 ==========");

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

    private static void closeTo(
            double expected,
            double actual,
            String field
    ) {
        if (!Double.isFinite(actual)
                || Math.abs(expected - actual) > 0.000001) {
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

    private static final class CapturingChatModel implements ChatModel {

        private final String response;

        private final List<List<Message>> requests = new ArrayList<>();

        private CapturingChatModel(String response) {
            this.response = response;
        }

        @Override
        public String chat(List<Message> messages) {
            requests.add(List.copyOf(messages));

            return response;
        }

        private int callCount() {
            return requests.size();
        }

        private List<Message> request(int index) {
            return requests.get(index);
        }
    }
}