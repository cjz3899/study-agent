package com.junzhecai.ai.agent.step06;

import com.junzhecai.ai.agent.Agent;
import com.junzhecai.ai.agent.step03.ReActAgent;
import com.junzhecai.ai.llm.ChatModel;
import com.junzhecai.ai.llm.Json;
import com.junzhecai.ai.llm.Message;
import com.junzhecai.ai.llm.Models;

import java.math.BigDecimal;
import java.math.MathContext;
import java.util.ArrayList;
import java.util.List;
import java.util.Locale;
import java.util.Map;
import java.util.Objects;
import java.util.regex.Matcher;
import java.util.regex.Pattern;

public interface RouterAgent extends Agent {

    enum Intent {
        WEATHER, MATH, CHAT;

        public static Intent from(String value) {
            if (value == null) {
                return null;
            }
            return switch (value.trim().toLowerCase(Locale.ROOT)) {
                case "weather" -> WEATHER;
                case "math" -> MATH;
                case "chat" -> CHAT;
                default -> null;
            };
        }
    }

    class Impl implements RouterAgent {

        protected static final Map<String, Object> CRITERIA = Map.of(
                "weather", "用户明确希望查询天气",
                "math", "用户希望执行具体的四则运算",
                "chat", "普通聊天、知识问答或其他任务"
        );

        private static final String ROUTER_PROMPT = """
                你是意图识别路由器。根据用户希望完成的任务，从以下选项中选择一个意图。
                %s
                仅提及某个词不代表用户要求执行对应任务。
                只返回一个 JSON 对象，例如 {"intent":"weather"}。
                """.formatted(Json.write(CRITERIA));

        private static final List<String> CITIES = List.of(
                "北京", "上海", "广州", "深圳", "杭州", "成都"
        );

        private static final Pattern EXPRESSION = Pattern.compile(
                "(-?\\d+(?:\\.\\d+)?)\\s*([+*/-])\\s*(-?\\d+(?:\\.\\d+)?)"
        );

        private final ChatModel model;
        private final List<Map<String, Object>> lastTrace = new ArrayList<>();

        public Impl(ChatModel model) {
            this.model = Objects.requireNonNull(model);
        }

        @Override
        public String name() {
            return "Step06 - 意图识别与智能路由";
        }

        @Override
        public String chat(String input) {
            lastTrace.clear();
            if (input == null || input.isBlank()) {
                addTrace("error", "输入异常", "用户输入为空");
                return "请输入有效的问题。";
            }

            addTrace("input", "接收用户输入", input);
            Intent intent = resolveIntent(input);
            addTrace("route", "确定处理路径", intent.name());

            String answer = switch (intent) {
                case WEATHER -> handleWeather(input);
                case MATH -> handleMath(input);
                case CHAT -> handleChat(input);
            };

            addTrace("final", "返回最终回答", answer);
            return answer;
        }

        protected Intent resolveIntent(String input) {
            return llmJudge(input);
        }

        protected Intent llmJudge(String input) {
            String raw = model.chat(List.of(
                    Message.system(ROUTER_PROMPT),
                    Message.user(input)
            ));

            if (raw == null || raw.isBlank()) {
                addTrace("fallback", "意图识别结果为空", "使用普通对话处理");
                return Intent.CHAT;
            }

            String cleaned = raw.trim()
                    .replaceFirst("^```\\w*\\s*", "")
                    .replaceFirst("```\\s*$", "")
                    .trim();

            Intent intent;
            try {
                intent = Intent.from(Json.str(Json.parse(cleaned), "intent"));
            } catch (IllegalArgumentException e) {
                addTrace("fallback", "意图 JSON 解析失败", "使用普通对话处理");
                return Intent.CHAT;
            }

            if (intent == null) {
                addTrace("fallback", "无法识别意图字段", "使用普通对话处理");
                return Intent.CHAT;
            }

            addTrace("llm", "聊天模型识别意图", intent.name());
            return intent;
        }

        private String handleWeather(String input) {
            List<String> matched = CITIES.stream().filter(input::contains).toList();
            if (matched.isEmpty()) {
                addTrace("weather", "缺少城市", "需要补充城市名称");
                return "请提供要查询的城市名称，例如北京或上海。";
            }
            if (matched.size() > 1) {
                addTrace("weather", "匹配到多个城市", matched.toString());
                return "当前演示一次支持查询一个城市，请指定其中一个城市。";
            }

            String city = matched.getFirst();
            String result = ReActAgent.MockWeather.query(city);
            addTrace("weather", "执行天气查询", city + " -> " + result);
            return city + "的演示天气：" + result + "。";
        }

        private String handleMath(String input) {
            String result = calculate(input);
            addTrace("math", "执行本地计算", result);
            return "计算结果：" + result + "。";
        }

        private String calculate(String input) {
            String normalized = input.replace("乘以", "*")
                    .replace("除以", "/")
                    .replace("加上", "+")
                    .replace("减去", "-")
                    .replace("乘", "*")
                    .replace("加", "+")
                    .replace("减", "-")
                    .replace("×", "*")
                    .replace("÷", "/");

            Matcher matcher = EXPRESSION.matcher(normalized);
            if (!matcher.find()) {
                return "未识别到有效算式";
            }

            String before = normalized.substring(0, matcher.start()).trim();
            String after = normalized.substring(matcher.end()).trim();
            if (before.matches("(?s).*[\\d.+*/()（）^-]$")
                    || after.matches("(?s)^[\\d.+*/()（）^-].*")
                    || EXPRESSION.matcher(after).find()) {
                return "当前只支持一个包含两个数字的四则运算";
            }

            BigDecimal left = new BigDecimal(matcher.group(1));
            String operator = matcher.group(2);
            BigDecimal right = new BigDecimal(matcher.group(3));
            if ("/".equals(operator) && right.signum() == 0) {
                return "除数不能为0";
            }

            BigDecimal result = switch (operator) {
                case "+" -> left.add(right);
                case "-" -> left.subtract(right);
                case "*" -> left.multiply(right);
                case "/" -> left.divide(right, MathContext.DECIMAL64);
                default -> throw new IllegalArgumentException("未知运算符");
            };
            return result.stripTrailingZeros().toPlainString();
        }

        private String handleChat(String input) {
            addTrace("chat", "执行普通对话", "调用聊天模型生成回答");
            String answer = model.chat(List.of(
                    Message.system("你是一个友好的中文聊天助手。请准确、清晰地回答问题，不确定时如实说明。"),
                    Message.user(input)
            ));
            return answer == null || answer.isBlank() ? "模型没有返回有效内容。" : answer;
        }

        protected void addTrace(String type, String label, String detail) {
            lastTrace.add(Map.of("type", type, "label", label, "detail", detail));
        }

        @Override
        public List<Map<String, Object>> trace() {
            return List.copyOf(lastTrace);
        }

        @Override
        public void reset() {
            lastTrace.clear();
        }
    }

    static void runDemo(RouterAgent agent, String[] args) {
        List<String> questions = args.length > 0
                ? List.of(String.join(" ", args))
                : List.of("北京今天天气怎么样？", "帮我计算12乘以8", "什么是Java多态？");

        System.out.println("[场景] " + agent.name());
        System.out.println("[模型] " + Models.modelName());
        for (String question : questions) {
            System.out.println("[用户] " + question);
            System.out.println("[助手] " + agent.chat(question));
            for (var event : agent.trace()) {
                System.out.printf("  [%s] %s —— %s%n",
                        event.get("type"), event.get("label"), event.get("detail"));
            }
        }
    }

    static void main(String[] args) {
        ChatModel model = Models.openAiOrNull();
        if (model == null) {
            System.out.println("请先配置聊天模型的 API Key。");
            return;
        }
        runDemo(new Impl(model), args);
    }
}
