package com.junzhecai.ai.agent;

import java.util.List;
import java.util.Map;

/**
 * 所有智能体场景的统一契约接口
 * 从 Step01 到后续的 ToolCall / 记忆 / 运行时护栏，每个场景都实现同一套接口，
 * 方便统一调用、对比效果并观察执行轨迹
 */
public interface Agent {

    /**
     * 场景名称，用于展示当前是哪一步智能体
     */
    String name();

    /**
     * 执行一轮对话：接收用户输入，返回最终回答
     */
    String chat(String input);

    /**
     * 返回最近一次对话的执行轨迹（type / label / detail），用于可观测性调试
     */
    default List<Map<String, Object>> trace() {
        return List.of();
    }

    /**
     * 重置智能体内部状态（如会话历史、记忆等）
     */
    default void reset() {
    }
}
