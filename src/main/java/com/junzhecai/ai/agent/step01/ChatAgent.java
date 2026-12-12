package com.junzhecai.ai.agent.step01;

import com.junzhecai.ai.agent.Agent;
import com.junzhecai.ai.llm.ChatModel;
import com.junzhecai.ai.llm.Message;
import com.junzhecai.ai.llm.Models;

import java.util.List;

/**
 * Step01 · 对话智能体（最小 MVP）。
 * <p>
 * 只做一件事：把用户的输入包装成 {@code Message.user(input)} 发给模型并返回结果。
 * 没有任何系统人设、记忆或工具，用来验证底层 {@link ChatModel} 通路已打通。
 */
public interface ChatAgent extends Agent {

    class Impl implements ChatAgent {

        private final ChatModel model;

        public Impl(ChatModel model) {
            this.model = model;
        }

        @Override
        public String name() {
            return "Step01 - 对话智能体（最小 MVP）";
        }

        @Override
        public String chat(String input) {
            return model.chat(List.of(Message.user(input)));
        }
    }

    static void main(String[] args) {
        ChatModel model = Models.defaultModel();
        ChatAgent agent = new Impl(model);

        String input = args.length > 0 ? String.join(" ", args) : "用一句话介绍你自己";
        System.out.println("[场景] " + agent.name());
        System.out.println("[模型] " + Models.modelName());
        System.out.println("[输入] " + input);
        System.out.println("[输出] " + agent.chat(input));
    }
}
