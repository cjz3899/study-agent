package com.junzhecai.ai.llm;

import java.util.Map;

@FunctionalInterface
public interface DecisionModel {

    Decision choice(String state, String questionName, String instructions,
                    Map<String, Object> criteria);

    record Decision(String choice, double confidence, Map<String, Double> probabilities) {
        public Decision {
            probabilities = probabilities == null ? Map.of() : Map.copyOf(probabilities);
        }
    }
}
