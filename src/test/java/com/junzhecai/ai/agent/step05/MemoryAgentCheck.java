package com.junzhecai.ai.agent.step05;

import com.junzhecai.ai.llm.ChatModel;
import com.junzhecai.ai.llm.Message;

import java.io.IOException;
import java.io.InputStream;
import java.nio.file.Files;
import java.nio.file.Path;
import java.util.*;
import java.util.stream.Stream;

public final class MemoryAgentCheck {

    public static void main(String[] args) throws IOException {
        Path directory = Files.createTempDirectory("study-agent-step05-");

        try {
            testShortMemory(directory);
            testLongMemory(directory);
            testMemoryReload(directory);
            testMemoryUpdate(directory);
            testMultipleRecall(directory);
            testNoRecall(directory);
            testCompression(directory);
            testSummaryLimit(directory);
            testReset(directory);
            testModelFailure(directory);
            testEmptyInput(directory);

            System.out.println();
            System.out.println("Step05 全部 11 项自测通过！");

        } finally {
            deleteDirectory(directory);
        }
    }

    /**
     * 是否保留上一轮完整问答
     */
    private static void testShortMemory(Path directory) {
        ScriptedChatModel model = new ScriptedChatModel(
                "你好，蔡俊哲。",
                "你叫蔡俊哲。"
        );

        MemoryAgent.Impl agent = new MemoryAgent.Impl(
                model,
                directory.resolve("short.properties")
        );

        agent.chat("我叫蔡俊哲。");

        String answer = agent.chat("我叫什么名字？");

        equal("你叫蔡俊哲。", answer, "短期记忆回答");

        List<Message> request = model.request(1);

        equal(4, request.size(), "第二轮消息数量");

        equal(
                Message.user("我叫蔡俊哲。"),
                request.get(1),
                "保留第一轮问题"
        );

        equal(
                Message.assistant("你好，蔡俊哲。"),
                request.get(2),
                "保留第一轮回答"
        );

        equal(
                Message.user("我叫什么名字？"),
                request.getLast(),
                "当前问题"
        );

        passed("短期记忆");
    }

    /**
     * 验证长期事实能否写入磁盘
     */
    private static void testLongMemory(Path directory) throws IOException {
        Path file = directory.resolve("long.properties");

        ScriptedChatModel model = new ScriptedChatModel(
                "你喜欢冰拿铁。"
        );

        MemoryAgent.Impl agent = new MemoryAgent.Impl(model, file);

        agent.rememberInDatabase("coffee", "冰拿铁");

        check(Files.exists(file), "长期记忆文件未生成");

        Properties properties = new Properties();

        try (InputStream in = Files.newInputStream(file)) {
            properties.load(in);
        }

        equal(
                "冰拿铁",
                properties.getProperty("db.coffee"),
                "持久化长期记忆"
        );

        agent.chat("我喜欢喝什么咖啡？");

        String memory = findBlock(model.request(0), "【长期记忆】");

        check(memory.contains("coffee = 冰拿铁"), "长期记忆未注入上下文");

        passed("长期记忆写入与召回");
    }

    /**
     * 验证重建实例后能否恢复记忆
     */
    private static void testMemoryReload(Path directory) {
        Path file = directory.resolve("reload.properties");

        MemoryAgent.Impl first = new MemoryAgent.Impl(
                new ScriptedChatModel(),
                file
        );

        first.rememberInDatabase("name", "蔡俊哲");
        first.rememberInDatabase("project", "study-agent");

        ScriptedChatModel model = new ScriptedChatModel(
                "你叫蔡俊哲，正在开发study-agent。"
        );

        MemoryAgent.Impl second = new MemoryAgent.Impl(model, file);

        second.chat("我叫什么名字，正在开发什么项目？");

        String memory = findBlock(model.request(0), "【长期记忆】");

        check(memory.contains("name = 蔡俊哲"), "重建实例后姓名丢失");
        check(memory.contains("project = study-agent"), "重建实例后项目丢失");

        passed("重建实例恢复长期记忆");
    }

    /**
     * 验证新事实能否覆盖旧事实
     */
    private static void testMemoryUpdate(Path directory) {
        Path file = directory.resolve("update.properties");

        MemoryAgent.Impl first = new MemoryAgent.Impl(
                new ScriptedChatModel(),
                file
        );

        first.rememberInDatabase("coffee", "冰拿铁");
        first.rememberInDatabase("coffee", "美式咖啡");

        ScriptedChatModel model = new ScriptedChatModel(
                "你喜欢美式咖啡。"
        );

        MemoryAgent.Impl second = new MemoryAgent.Impl(model, file);

        second.chat("我喜欢喝什么咖啡？");

        String memory = findBlock(model.request(0), "【长期记忆】");

        check(memory.contains("coffee = 美式咖啡"), "长期记忆更新失败");
        check(!memory.contains("冰拿铁"), "旧记忆没有被替换");

        passed("更新长期记忆");
    }

    /**
     * 验证能否同时召回多个相关字段
     */
    private static void testMultipleRecall(Path directory) {
        ScriptedChatModel model = new ScriptedChatModel(
                "你叫蔡俊哲，正在开发study-agent。"
        );

        MemoryAgent.Impl agent = new MemoryAgent.Impl(
                model,
                directory.resolve("multiple.properties")
        );

        agent.rememberInDatabase("name", "蔡俊哲");
        agent.rememberInDatabase("coffee", "冰拿铁");
        agent.rememberInDatabase("project", "study-agent");

        agent.chat("我叫什么名字，正在开发什么项目？");

        String memory = findBlock(model.request(0), "【长期记忆】");

        check(memory.contains("name = 蔡俊哲"), "未召回姓名");
        check(memory.contains("project = study-agent"), "未召回项目");
        check(!memory.contains("coffee"), "召回了无关的咖啡记忆");

        passed("同时召回多个相关字段");
    }

    /**
     * 验证是否过滤无关长期记忆
     */
    private static void testNoRecall(Path directory) {
        ScriptedChatModel model = new ScriptedChatModel(
                "你好。"
        );

        MemoryAgent.Impl agent = new MemoryAgent.Impl(
                model,
                directory.resolve("none.properties")
        );

        agent.rememberInDatabase("coffee", "冰拿铁");

        agent.chat("你好");

        equal(
                "",
                findBlock(model.request(0), "【长期记忆】"),
                "无关问题不应注入长期记忆"
        );

        equal(2, model.request(0).size(), "无记忆命中时消息数量");

        passed("过滤无关长期记忆");
    }

    /**
     * 验证是否触发滑动窗口压缩
     */
    private static void testCompression(Path directory) {
        ScriptedChatModel model = new ScriptedChatModel(
                "第一轮回答",
                "第二轮回答",
                "第三轮回答",
                "第四轮回答"
        );

        MemoryAgent.Impl agent = new MemoryAgent.Impl(
                model,
                directory.resolve("compression.properties")
        );

        agent.chat("第一轮问题");
        agent.chat("第二轮问题");
        agent.chat("第三轮问题");

        check(
                agent.trace().stream()
                        .anyMatch(event -> "compress".equals(event.get("type"))),
                "第三轮结束后没有触发压缩"
        );

        agent.chat("第四轮问题");

        List<Message> request = model.request(3);

        String summary = findBlock(request, "【历史摘要】");

        check(summary.contains("第一轮问题"), "摘要缺少第一轮问题");
        check(summary.contains("第一轮回答"), "摘要缺少第一轮回答");

        check(
                !request.contains(Message.user("第一轮问题")),
                "第一轮原始问题没有移出滑动窗口"
        );

        check(
                !request.contains(Message.assistant("第一轮回答")),
                "第一轮原始回答没有移出滑动窗口"
        );

        check(
                request.contains(Message.user("第二轮问题")),
                "第二轮问题丢失"
        );

        check(
                request.contains(Message.assistant("第三轮回答")),
                "第三轮回答丢失"
        );

        equal(7, request.size(), "第四轮请求消息数量");

        passed("滑动窗口与上下文压缩");

        printRequests(model);
        printTrace(agent);
    }

    /**
     * 验证摘要数量是否受到限制
     */
    private static void testSummaryLimit(Path directory) {
        ScriptedChatModel model = new ScriptedChatModel(
                "回答1",
                "回答2",
                "回答3",
                "回答4",
                "回答5",
                "回答6",
                "回答7"
        );

        MemoryAgent.Impl agent = new MemoryAgent.Impl(
                model,
                directory.resolve("limit.properties")
        );

        for (int i = 1; i <= 7; i++) {
            agent.chat("问题" + i);
        }

        List<Message> request = model.request(6);

        String summary = findBlock(request, "【历史摘要】");

        check(!summary.contains("问题1"), "最早摘要未被淘汰");
        check(summary.contains("问题2"), "第二轮摘要丢失");
        check(summary.contains("问题3"), "第三轮摘要丢失");
        check(summary.contains("问题4"), "第四轮摘要丢失");

        equal(
                4L,
                summary.lines().count(),
                "摘要标题及三条摘要"
        );

        check(
                request.contains(Message.user("问题5")),
                "第五轮完整问题丢失"
        );

        check(
                request.contains(Message.user("问题6")),
                "第六轮完整问题丢失"
        );

        passed("摘要数量上限");
    }

    /**
     * 验证清空会话后是否保留长期记忆
     */
    private static void testReset(Path directory) {
        ScriptedChatModel model = new ScriptedChatModel(
                "回答1",
                "回答2",
                "回答3",
                "你喜欢冰拿铁。"
        );

        MemoryAgent.Impl agent = new MemoryAgent.Impl(
                model,
                directory.resolve("reset.properties")
        );

        agent.rememberInDatabase("coffee", "冰拿铁");

        agent.chat("旧问题1");
        agent.chat("旧问题2");
        agent.chat("旧问题3");

        agent.reset();

        equal(0, agent.trace().size(), "重置后的执行轨迹");

        agent.chat("我喜欢喝什么咖啡？");

        List<Message> request = model.request(3);

        equal(3, request.size(), "新会话请求消息数量");

        equal(
                "",
                findBlock(request, "【历史摘要】"),
                "重置后历史摘要未清空"
        );

        check(
                request.stream()
                        .noneMatch(message -> message.content().contains("旧问题")),
                "重置后仍存在旧会话"
        );

        check(
                findBlock(request, "【长期记忆】").contains("冰拿铁"),
                "重置后长期记忆丢失"
        );

        passed("重置会话并保留长期记忆");
    }

    /**
     * 验证模型异常是否污染会话
     */
    private static void testModelFailure(Path directory) {
        List<List<Message>> requests = new ArrayList<>();

        ChatModel model = messages -> {
            requests.add(List.copyOf(messages));

            if (requests.size() == 1) {
                throw new IllegalStateException("模拟模型调用失败");
            }

            return "恢复正常";
        };

        MemoryAgent.Impl agent = new MemoryAgent.Impl(
                model,
                directory.resolve("failure.properties")
        );

        try {
            agent.chat("失败的问题");

            throw new AssertionError("应当出现模型调用异常");
        } catch (IllegalStateException e) {
            equal("模拟模型调用失败", e.getMessage(), "模型异常信息");
        }

        agent.chat("新的问题");

        equal(
                2,
                requests.get(1).size(),
                "失败请求不应留下不完整的会话"
        );

        equal(
                Message.user("新的问题"),
                requests.get(1).getLast(),
                "恢复后的用户问题"
        );

        passed("模型失败后的记忆一致性");
    }

    /**
     * 验证空输入是否跳过模型请求
     */
    private static void testEmptyInput(Path directory) {
        ScriptedChatModel model = new ScriptedChatModel();

        MemoryAgent.Impl agent = new MemoryAgent.Impl(
                model,
                directory.resolve("empty.properties")
        );

        equal("请输入有效的问题。", agent.chat("   "), "空输入处理");

        equal(0, model.callCount(), "空输入不应调用模型");

        passed("空输入处理");
    }

    private static String findBlock(List<Message> messages, String title) {
        return messages.stream()
                .map(Message::content)
                .filter(content -> content.startsWith(title))
                .findFirst()
                .orElse("");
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

    private static void printTrace(MemoryAgent agent) {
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

    private static void deleteDirectory(Path directory) throws IOException {
        try (Stream<Path> paths = Files.walk(directory)) {
            List<Path> files = paths.sorted(Comparator.reverseOrder()).toList();

            for (Path file : files) {
                Files.deleteIfExists(file);
            }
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