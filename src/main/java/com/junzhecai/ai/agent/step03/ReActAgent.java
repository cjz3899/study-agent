package com.junzhecai.ai.agent.step03;

import com.junzhecai.ai.agent.Agent;
import com.junzhecai.ai.llm.ChatModel;
import com.junzhecai.ai.llm.Json;
import com.junzhecai.ai.llm.Message;
import com.junzhecai.ai.llm.Models;

import java.time.LocalDateTime;
import java.time.format.DateTimeFormatter;
import java.util.ArrayList;
import java.util.List;
import java.util.Map;
import java.util.regex.Matcher;
import java.util.regex.Pattern;

public interface ReActAgent extends Agent {

    class Impl implements ReActAgent {

        private final ChatModel model;

        private final List<Map<String, Object>> lastTrace = new ArrayList<>();

        private static final int MAX_STEPS = 5;

        private static final Pattern EXPRESSION = Pattern.compile(
                "\\s*(-?\\d+(?:\\.\\d+)?)\\s*([+*/-])\\s*(-?\\d+(?:\\.\\d+)?)\\s*"
        );

        private static final String SYSTEM_PROMPT = """
                你是一个使用 ReAct 模式解决问题的智能体。
                
                每一轮只能输出一个 JSON 对象，格式二选一。
                1. 需要调用工具时：
                {"action":"工具名","action_input":"工具参数"}
                
                2. 已经获得足够信息时：
                {"final":"最终答案"}
                
                可用工具：
                - get_weather(city)：查询演示城市天气，例如北京、上海。
                - calculator(expression)：计算包含两个数字的四则运算，例如 12*8。
                - get_time()：获取当前时间，参数传入空字符串。
                
                执行规则：
                1. 涉及天气、时间、计算时，优先调用对应工具。
                2. 工具执行结果会以 Observation: 开头返回。
                3. 根据工具结果继续判断是否需要调用其他工具。
                4. 禁止编造工具执行结果。
                5. 最终答案使用简体中文。
                6. 不要输出 JSON 以外的内容。
                """;

        public Impl(ChatModel model) {
            this.model = model;
        }

        @Override
        public String name() {
            return "Step03 - ReAct 智能体（思考-行动-观察循环）";
        }

        @Override
        public String chat(String input) {
            lastTrace.clear();

            List<Message> messages = new ArrayList<>();
            messages.add(Message.system(SYSTEM_PROMPT));
            messages.add(Message.user(input));

            addTrace("input", "接收用户问题", input);

            for (int step = 1; step <= MAX_STEPS; step++) {
                String raw = model.chat(List.copyOf(messages));
                if (raw == null || raw.isBlank()) {
                    addTrace("error", "模型返回空内容", "第" + step + "步");
                    return "模型没有返回有效内容。";
                }
                raw = stripCodeFence(raw.trim());

                Object parsed;

                try {
                    parsed = Json.parse(raw);
                } catch (Exception e) {
                    addTrace("error", "模型回复格式异常", raw);
                    return "模型未按约定返回 JSON。";
                }

                String answer = Json.str(parsed, "final");
                if (answer != null && !answer.isBlank()) {
                    addTrace("final", "第" + step + "步：生成最终答案", answer);
                    return answer;
                }

                String action = Json.str(parsed, "action");
                String actionInput = Json.str(parsed, "action_input");
                if (action == null || action.isBlank()) {
                    addTrace("error", "缺少工具名称", raw);
                    return "模型返回的 JSON 缺少有效的 action 或 final 字段。";
                }

                addTrace(
                        "action",
                        "第" + step + "步：调用工具",
                        action + "(" + (actionInput == null ? "" : actionInput) + ")"
                );

                String observation = executeTool(action, actionInput);

                addTrace(
                        "observation",
                        "第" + step + "步：获取工具执行结果",
                        observation
                );

                messages.add(Message.assistant(raw));
                messages.add(Message.user("Observation: " + observation));
            }

            String result = "已达最大步数 " + MAX_STEPS + "，循环终止。";
            addTrace("limit", "达到最大步数", result);
            return result;
        }

        private String executeTool(String action, String input) {
            try {
                return switch (action) {
                    case "get_weather" -> MockWeather.query(input);
                    case "calculator" -> String.valueOf(calc(input));
                    case "get_time" -> LocalDateTime.now()
                            .format(DateTimeFormatter.ofPattern("yyyy--MM--dd HH:mm:ss"));
                    default -> "未知工具：" + action;
                };
            } catch (IllegalArgumentException e) {
                return "工具执行失败：" + e.getMessage();
            }
        }

        private double calc(String expression) {
            Matcher matcher = EXPRESSION.matcher(
                    expression == null ? "" : expression
            );
            if (!matcher.matches()) {
                throw new IllegalArgumentException("无法解析表达式");
            }

            double left = Double.parseDouble(matcher.group(1));
            String operator = matcher.group(2);
            double right = Double.parseDouble(matcher.group(3));

            return switch (operator) {
                case "+" -> left + right;
                case "-" -> left - right;
                case "*" -> left * right;
                case "/" -> {
                    if (right == 0) {
                        throw new IllegalArgumentException("除数不能为 0");
                    }
                    // yield 是 switch 表达式里给这个分支产出一个值的关键字，return 是结束整个方法
                    // 在 -> { ... } 代码块分支中必须用 yield，在 -> 表达式 单行分支中不需要
                    yield left / right;
                }
                default -> throw new IllegalArgumentException("不支持的运算符");
            };
        }

        private String stripCodeFence(String text) {
            if (text.startsWith("```")) {
                return text.replaceFirst("^```\\w*\\s*", "")
                        .replaceFirst("```\\s*$", "")
                        .trim();
            }
            return text;
        }

        private void addTrace(String type, String label, String detail) {
            lastTrace.add(Map.of(
                    "type", type,
                    "label", label,
                    "detail", detail
            ));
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

    final class MockWeather {
        private static final Map<String, String> DATA = Map.of(
                "北京", "晴，26°",
                "上海", "多云，28°"
        );

        public static String query(String city) {
            String key = city == null ? "" : city.trim();
            return DATA.getOrDefault(
                    key,
                    "未收录城市" + key + "数据"
            );
        }
    }

    static void main(String[] args) {
        ChatModel model = Models.openAiOrNull();

        if (model == null) {
            System.out.println("未配置 API Key，请使用 ReActAgentCheck 进行离线自测。");
            return;
        }

        ReActAgent agent = new Impl(model);

        String input = args.length > 0
                ? String.join(" ", args)
                : "帮我查询北京的天气，再计算 12*8 等于多少。";

        System.out.println("[场景] " + agent.name());
        System.out.println("[模型] " + Models.modelName());
        System.out.println("[输入] " + input);

        String answer = agent.chat(input);

        System.out.println("[输出] " + answer);
        System.out.println("[执行轨迹]");

        for (Map<String, Object> event : agent.trace()) {
            System.out.println(
                    "  [" + event.get("type") + "] "
                            + event.get("label")
                            + " —— "
                            + event.get("detail")
            );
        }
    }
}
