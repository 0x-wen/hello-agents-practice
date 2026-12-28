import unittest
from unittest.mock import Mock

from react import ReActAgent


class ReActParsingTests(unittest.TestCase):
    def setUp(self):
        llm = Mock()
        executor = Mock()
        executor.getAvailableTools.return_value = "- Search: search"
        self.agent = ReActAgent(llm, executor, max_steps=2)

    def test_parse_output_accepts_finish_with_trailing_text(self):
        thought, action = self.agent._parse_output(
            "Thought: 已经得到答案。\n"
            "Action: Finish[学习 AI Agent 应从理论、实践和评测三个方面入手]\n"
            "（以上为最终回答）"
        )

        self.assertEqual(thought, "已经得到答案。")
        self.assertIn("Finish[", action)

    def test_parse_output_handles_code_fences(self):
        thought, action = self.agent._parse_output(
            "```text\n"
            "Thought: 可以结束了。\n"
            "Action: Finish[答案]\n"
            "```"
        )

        self.assertEqual(thought, "可以结束了。")
        self.assertEqual(action, "Finish[答案]")

    def test_malformed_finish_text_does_not_raise(self):
        self.agent.llm_client.think.return_value = (
            "Thought: 我准备结束。\n"
            "Action: Finish the answer"
        )

        result = self.agent.run("测试问题")

        self.assertIsNone(result)

    def test_exact_finish_response_matches(self):
        thought, action = self.agent._parse_output(
            "Thought: 用户想系统学习 AI Agent 评测。已有信息足以覆盖学习路径、"
            "核心指标、主流基准、工具框架、实践步骤和常见误区，因此无需继续搜索，"
            "直接整理成可执行的学习方案。\n"
            "\n"
            "Action: Finish[学习 AI Agent 评测，建议按“基础认知 → 指标体系 → "
            "基准与工具 → 动手复现 → 自建评测集 → 进阶专题”的路线推进。]"
        )

        self.assertEqual(
            thought,
            "用户想系统学习 AI Agent 评测。已有信息足以覆盖学习路径、"
            "核心指标、主流基准、工具框架、实践步骤和常见误区，因此无需继续搜索，"
            "直接整理成可执行的学习方案。",
        )
        self.assertIn("Finish[", action)


if __name__ == "__main__":
    unittest.main()
