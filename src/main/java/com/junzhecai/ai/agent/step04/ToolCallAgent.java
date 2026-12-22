package com.junzhecai.ai.agent.step04;

import com.junzhecai.ai.agent.Agent;
import com.junzhecai.ai.agent.step03.ReActAgent;
import com.junzhecai.ai.llm.*;

import java.util.ArrayList;
import java.util.List;
import java.util.Map;
import java.util.regex.Matcher;
import java.util.regex.Pattern;

public interface ToolCallAgent extends Agent {

    class Impl implements ToolCallAgent {

        private final ChatModel model;

        private final List<Map<String, Object>> lastTrace = new ArrayList<>();

        private static final int MAX_ROUNDS = 5;

        private static final Pattern EXPRESSION = Pattern.compile(
                "\\s*(-?\\d+(?:\\.\\d+)?)\\s*([+*/-])\\s*(-?\\d+(?:\\.\\d+)?)\\s*"
        );

        private static final String SYSTEM_PROMPT = """
                你是一个能够使用工具解决问题的智能体
                
                涉及天气查询和数学计算时，优先使用提供的工具。
                可以根据任务需要调用一个或多个工具。
                获得工具结果后，根据真实结果回答用户。
                天气工具提供的是演示数据，请明确说明。
                工具执行失败时如实说明原因。
                最终使用简体中文自然语言回答。
                """;

        private static final List<Map<String, Object>> TOOLS = List.of(
                tool(
                        "get_weather",
                        "查询指定城市的演示天气",
                        Map.of(
                                "type", "object",
                                "properties", Map.of(
                                        "city", Map.of(
                                                "type", "string",
                                                "description", "城市名称，例如北京、上海"
                                        )
                                ),
                                "required", List.of("city"),
                                "additionalProperties", false
                        )
                ),
                tool(
                        "calculator",
                        "计算包含两个数字的四则运算表达式",
                        Map.of(
                                "type", "object",
                                "properties", Map.of(
                                        "expression", Map.of(
                                                "type", "string",
                                                "description", "四则运算表达式，例如12*8"
                                        )
                                ),
                                "required", List.of("expression"),
                                "additionalProperties", false
                        )
                )
        );

        public Impl(ChatModel model) {
            this.model = model;
        }

        private static Map<String, Object> tool(String name, String description, Map<String, Object> parameters) {
            Map<String, Object> function = Json.obj();
            function.put("name", name);
            function.put("description", description);
            function.put("parameters", parameters);

            Map<String, Object> schema = Json.obj();
            schema.put("type", "function");
            schema.put("function", function);
            return schema;
        }


        @Override
        public String name() {
            return "Step04 - Function Calling 原生工具调用";
        }

        @Override
        public String chat(String input) {
            lastTrace.clear();

            List<Message> messages = new ArrayList<>();
            messages.add(Message.system(SYSTEM_PROMPT));
            messages.add(Message.user(input));

            addTrace("input", "接受用户问题", input);

            for (int round = 1; round <= MAX_ROUNDS; round++) {
                ChatResponse reply = model.chat(
                        List.copyOf(messages),
                        TOOLS
                );

                if (!reply.hasToolsCalls()) {
                    String answer = reply.content();
                    if (answer == null || answer.isBlank()) {
                        addTrace("error", "模型返回空内容", "第" + round + "轮");
                        return "模型没有返回有效内容。";
                    }

                    addTrace(
                            "final",
                            "第" + round + "轮：生成最终答案",
                            answer
                    );
                    return answer;
                }

                messages.add(new Message(
                        "assistant",
                        reply.content(),
                        reply.toolCalls(),
                        null
                ));

                addTrace(
                        "tool_calls",
                        "第" + round + "轮：模型申请调用工具",
                        "共" + reply.toolCalls().size() + "个工具"
                );

                for (ToolCall call : reply.toolCalls()) {
                    addTrace(
                            "action",
                            "执行工具" + call.name(),
                            "id=" + call.id() + "，参数=" + call.argumentsJson()
                    );

                    String result = execute(call);

                    messages.add(Message.tool(call.id(), result));

                    addTrace(
                            "observation",
                            "工具执行结果",
                            "id=" + call.id() + "，结果=" + result
                    );
                }
            }

            String result = "已达最大模型调用轮数 " + MAX_ROUNDS + "，循环终止。";

            addTrace("limit", "达到最大轮数", result);

            return result;
        }

        private String execute(ToolCall call) {
            try {
                Object parsed = Json.parse(call.argumentsJson());
                if (!(parsed instanceof Map<?, ?> args)) {
                    return "工具参数必须是 JSON 对象";
                }

                return switch (call.name()) {
                    case "get_weather" -> {
                        String city = requiredString(args, "city");
                        yield ReActAgent.MockWeather.query(city);
                    }
                    case "calculator" -> {
                        String expression = requiredString(args, "expression");
                        yield String.valueOf(calc(expression));
                    }
                    default -> "未知工具：" + call.name();
                };
            } catch (IllegalArgumentException e) {
                return "工具执行失败：" + e.getMessage();
            }
        }

        private double calc(String expression) {
            Matcher matcher = EXPRESSION.matcher(expression);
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
                    yield left / right;
                }
                default -> throw new IllegalArgumentException("不支持的运算符");
            };
        }

        private String requiredString(Map<?, ?> args, String key) {
            Object value = args.get(key);

            if (!(value instanceof String text) || text.isBlank()) {
                throw new IllegalArgumentException(
                        "缺少有效的字符串参数：" + key
                );
            }

            if (args.size() != 1) {
                throw new IllegalArgumentException("存在未声明的工具参数");
            }
            return text.trim();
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

    static void main(String[] args) {
        ChatModel model = Models.openAiOrNull();

        if (model == null) {
            System.out.println(
                    "未配置 API key，请调用 ToolCallAgentCheck 进行离线测试。"
            );
            return;
        }

        ToolCallAgent agent = new Impl(model);

        String input = args.length > 0
                ? String.join(" ", args)
                : "帮我查询北京天气，并计算12乘以8。";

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
