package com.junzhecai.ai.agent.step06;

import com.junzhecai.ai.llm.ChatModel;
import com.junzhecai.ai.llm.DecisionModel;
import com.junzhecai.ai.llm.JevModel;
import com.junzhecai.ai.llm.Models;

public interface JevRouterAgent extends RouterAgent {

    double CONFIDENCE_GATE = 0.75;

    class Impl extends RouterAgent.Impl implements JevRouterAgent {

        private final DecisionModel decisionModel;

        public Impl(ChatModel model) {
            this(model, JevModel.fromConfigOrNull());
        }

        public Impl(ChatModel model, DecisionModel decisionModel) {
            super(model);
            this.decisionModel = decisionModel;
        }

        @Override
        public String name() {
            return "Step06+ - Jev 决策模型路由";
        }

        @Override
        protected Intent resolveIntent(String input) {
            if (decisionModel == null) {
                return fallback(input, "未配置决策模型");
            }

            DecisionModel.Decision decision;
            try {
                decision = decisionModel.choice(input, "intent", "用户希望助手完成什么任务？", CRITERIA);
            } catch (RuntimeException e) {
                if (Thread.currentThread().isInterrupted()) {
                    throw e;
                }
                String detail = e.getMessage() == null ? e.getClass().getSimpleName() : e.getMessage();
                addTrace("fallback", "决策模型调用失败", "回退到聊天模型识别意图（原因：" + detail + "）");
                return llmJudge(input);
            }

            if (decision == null) {
                return fallback(input, "决策模型没有返回结果");
            }

            Intent intent = Intent.from(decision.choice());
            double confidence = decision.confidence();
            addTrace("decision", "决策模型分类结果",
                    "意图=" + decision.choice() + "，置信度=" + confidence
                            + "，概率分布=" + decision.probabilities());

            if (intent == null || !Double.isFinite(confidence) || confidence < 0 || confidence > 1) {
                return fallback(input, "决策结果无效");
            }
            if (confidence < CONFIDENCE_GATE) {
                return fallback(input, "决策置信度不足，" + confidence + " < " + CONFIDENCE_GATE);
            }

            addTrace("accepted", "接受决策模型结果", confidence + " >= " + CONFIDENCE_GATE);
            return intent;
        }

        private Intent fallback(String input, String reason) {
            addTrace("fallback", reason, "回退到聊天模型识别意图");
            return llmJudge(input);
        }
    }

    static void main(String[] args) {
        ChatModel model = Models.openAiOrNull();
        if (model == null) {
            System.out.println("请先配置聊天模型的 API Key。");
            return;
        }

        DecisionModel decisionModel = JevModel.fromConfigOrNull();
        System.out.println("[决策模型] " + (decisionModel == null ? "未配置" : "已配置"));
        RouterAgent.runDemo(new JevRouterAgent.Impl(model, decisionModel), args);
    }
}
