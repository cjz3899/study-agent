package com.junzhecai.ai.agent.step02;

import com.junzhecai.ai.agent.Agent;
import com.junzhecai.ai.llm.ChatModel;
import com.junzhecai.ai.llm.Message;
import com.junzhecai.ai.llm.Models;

import java.util.List;
import java.util.Map;
import java.util.concurrent.CopyOnWriteArrayList;

/**
 * Step02 · 提示词工程智能体。
 * <p>
 * 对比 Step01 的两处升级：
 * <ol>
 *   <li>在用户消息前注入结构化 {@code SYSTEM_PROMPT}（角色 / 背景 / 任务与约束三层结构）；</li>
 *   <li>记录 {@link #trace()} 可观测轨迹，让每次执行经历了哪些步骤清晰可见。</li>
 * </ol>
 */
public interface PromptAgent extends Agent {

    class Impl implements PromptAgent {

        private final ChatModel model;
        private final List<Map<String, Object>> lastTrace = new CopyOnWriteArrayList<>();

        private static final String SYSTEM_PROMPT = """
                # 角色
                你是一位耐心的 AI 工程导师，专注讲清楚智能体的原理与 Java 实现。

                # 背景
                读者是熟悉 Java 后端开发、正在从 0 到 1 学习 AI Agent 的工程师。

                # 任务与约束
                1. 回答使用简体中文，先给结论，再展开解释。
                2. 尽量用生活化类比解释专业术语。
                3. 若用户要求“用一句话”，必须严格只回答一句话。
                4. 不确定的内容如实说明，禁止编造。
                """;

        public Impl(ChatModel model) {
            this.model = model;
        }

        @Override
        public String name() {
            return "Step02 - 提示词工程（System Prompt + 执行轨迹）";
        }

        @Override
        public String chat(String input) {
            lastTrace.clear();
            lastTrace.add(Map.of(
                    "type", "prompt",
                    "label", "注入系统提示词",
                    "detail", "角色 / 背景 / 任务与约束三层结构，长度 " + SYSTEM_PROMPT.length() + " 字符"));

            String answer = model.chat(List.of(
                    Message.system(SYSTEM_PROMPT),
                    Message.user(input)));

            lastTrace.add(Map.of(
                    "type", "final",
                    "label", "模型按人设作答",
                    "detail", "输出风格与约束已由 system 消息控制"));
            return answer;
        }

        @Override
        public List<Map<String, Object>> trace() {
            return List.copyOf(lastTrace);
        }
    }

    static void main(String[] args) {
        ChatModel model = Models.defaultModel();
        PromptAgent agent = new Impl(model);

        String input = args.length > 0 ? String.join(" ", args) : "用一句话解释什么是智能体";
        System.out.println("[场景] " + agent.name());
        System.out.println("[模型] " + Models.modelName());
        System.out.println("[输入] " + input);

        String output = agent.chat(input);
        System.out.println("[输出] " + output);
        System.out.println("[轨迹]");
        for (Map<String, Object> step : agent.trace()) {
            System.out.println("  · [" + step.get("type") + "] " + step.get("label") + " —— " + step.get("detail"));
        }
    }
}
