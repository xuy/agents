import importlib.resources
import os
import re
from typing import List, Optional, Dict, Any, Callable, Set
import yaml
from smolagents.agents import CodeAgent, PromptTemplates
from smolagents.models import ChatMessage
from smolagents.models import LiteLLMModel
from smolagents import CodeAgent, DuckDuckGoSearchTool, Tool
from smolagents.utils import AgentError
from textwrap import dedent

class InvalidToolReferenceError(AgentError):
    """Raised when an invalid tool reference is found in instructions"""
    pass

class ChipletCodeAgent(CodeAgent):
    """
    An extension of CodeAgent that supports explicit instructions for how to use tools.
    
    This agent allows specifying step-by-step instructions in natural language for how
    the tools should be used, making the agent's behavior more predictable and easier
    to reason about.

    Tool references in instructions should use the @tool syntax, e.g.:
    ```
    1. First use @web_search to find news
    2. Then use @summarize on the results
    ```

    Args:
        tools (`list[Tool]`): [`Tool`]s that the agent can use.
        model (`Callable[[list[dict[str, str]]], ChatMessage]`): Model that will generate the agent's actions.
        instructions (`str`, *optional*): Natural language instructions for how to use the tools.
        prompt_templates ([`~agents.PromptTemplates`], *optional*): Prompt templates.
        grammar (`dict[str, str]`, *optional*): Grammar used to parse the LLM output.
        additional_authorized_imports (`list[str]`, *optional*): Additional authorized imports for the agent.
        planning_interval (`int`, *optional*): Interval at which the agent will run a planning step.
        use_e2b_executor (`bool`, default `False`): Whether to use the E2B executor for remote code execution.
        max_print_outputs_length (`int`, *optional*): Maximum length of the print outputs.
        **kwargs: Additional keyword arguments.

    Example:
    ```python
    tools = [web_search, summarize]
    instructions = '''
    You first use @web_search to find the latest news about a company. 
    Then, use @web_search to also look for its latest financial report.
    You may also use @web_search to check out their website if there is one.
    Finally, produce a report with the information you found in a professional manner.
    '''
    
    agent = ChipletCodeAgent(
        tools=tools,
        model=model,
        instructions=instructions
    )
    result = agent.run(task="Research company Apple Inc")
    ```
    """

    def __init__(
        self,
        tools: List[Tool],
        model: Callable[[List[Dict[str, str]]], ChatMessage],
        instructions: Optional[str] = None,
        prompt_templates: Optional[PromptTemplates] = None,
        grammar: Optional[Dict[str, str]] = None,
        additional_authorized_imports: Optional[List[str]] = None,
        planning_interval: Optional[int] = None,
        use_e2b_executor: bool = False,
        max_print_outputs_length: Optional[int] = None,
        **kwargs,
    ):
        # Store tool names and instructions before super().__init__
        self.tool_names = {tool.name for tool in tools}
        self.instructions = instructions  # Set this before super().__init__
        
        # Initialize parent class
        super().__init__(
            tools=tools,
            model=model,
            prompt_templates=prompt_templates,
            grammar=grammar,
            additional_authorized_imports=additional_authorized_imports,
            planning_interval=planning_interval,
            use_e2b_executor=use_e2b_executor,
            max_print_outputs_length=max_print_outputs_length,
            **kwargs,
        )
        
        # Now validate instructions after we have logger
        if instructions:
            self._validate_and_transform_instructions(instructions)

    def _validate_and_transform_instructions(self, instructions: str) -> None:
        """
        Validates that all tool references in instructions are valid and transforms them.
        
        Args:
            instructions: Instructions containing @tool references
            
        Raises:
            InvalidToolReferenceError: If an invalid tool reference is found
        """
        # Find all @tool references
        tool_refs = set(re.findall(r'@(\w+)', instructions))
        
        # Check if all referenced tools exist
        invalid_tools = tool_refs - self.tool_names
        if invalid_tools:
            raise InvalidToolReferenceError(
                f"Instructions reference non-existent tools: {invalid_tools}. "
                f"Available tools are: {self.tool_names}",
                self.logger  # Pass the agent's logger to the error
            )

    def _transform_instructions(self, instructions: str) -> str:
        """
        Transforms @tool references into the format expected by the LLM.
        """
        def replace_tool(match):
            tool_name = match.group(1)
            return f"`{tool_name}`"
        
        return re.sub(r'@(\w+)', replace_tool, instructions)

    def initialize_system_prompt(self) -> str:
        """
        Initialize the system prompt, incorporating any provided instructions.
        """
        # Instead of using parent's initialize_system_prompt, we'll use the template directly
        # but handle the tool formatting ourselves
        tool_descriptions = "\n".join(
            f"- {tool.name}: {tool.description}" 
            for tool in self.tools.values()
        )
        
        managed_agent_descriptions = ""
        if self.managed_agents:
            managed_agent_descriptions = "\n\nYou can also call these specialized agents:\n" + "\n".join(
                f"- {agent.name}: {agent.description}"
                for agent in self.managed_agents.values()
            )

        imports_description = (
            "You can import from any package you want."
            if "*" in self.authorized_imports
            else f"You can only import from these packages: {self.authorized_imports}"
        )

        base_prompt = dedent(f'''You are a helpful AI coding assistant that writes Python code to solve tasks.
            You have access to the following tools that you can use in your code:
            {tool_descriptions}
            {managed_agent_descriptions}

            {imports_description}

            When writing code:
            1. Think through the problem step by step
            2. Write clean, well-documented Python code
            3. Use the provided tools as needed
            4. Use the final_answer() tool to return your final result

            Example:
            ```python
            # Search for information
            results = web_search("latest Apple financial report")

            # Return the final answer using the final_answer tool
            final_answer("Based on the search results: " + results)
            ```''').strip()

        if not self.instructions:
            return base_prompt

        instructions_prompt = dedent(f"""

            INSTRUCTIONS:
            I will provide you with specific instructions for how to use the tools to complete tasks.
            Here are your current instructions:

            {self.instructions}

            Follow these instructions carefully when generating code to complete the task.
            Make sure to use the tools exactly as specified in the instructions.
            """).strip()
        
        return base_prompt + instructions_prompt

    def run(
        self,
        task: str,
        stream: bool = False,
        reset: bool = True,
        images: Optional[List[str]] = None,
        additional_args: Optional[Dict] = None,
        instructions: Optional[str] = None,
    ):
        """
        Run the agent for the given task.

        Args:
            task (`str`): Task to perform.
            stream (`bool`): Whether to run in a streaming way.
            reset (`bool`): Whether to reset the conversation or keep it going from previous run.
            images (`list[str]`, *optional*): Paths to image(s).
            additional_args (`dict`): Any other variables to pass to the agent run.
            instructions (`str`, *optional*): Override the default instructions for this run only.
                Instructions can use @tool syntax to reference available tools.

        Returns:
            The result of running the agent on the task.
        """
        # If new instructions provided, validate and temporarily override default instructions
        if instructions is not None:
            self._validate_and_transform_instructions(instructions)
            original_instructions = self.instructions
            self.instructions = instructions

        try:
            # Transform instructions to LLM-friendly format
            current_instructions = self._transform_instructions(self.instructions) if self.instructions else None

            # Combine task with transformed instructions
            if current_instructions:
                enhanced_task = dedent(f"""
                    Task: {task}
                    
                    Instructions for completing this task:
                    {current_instructions}
                    """).strip()
            else:
                enhanced_task = task

            result = super().run(enhanced_task, stream, reset, images, additional_args)
        finally:
            # Restore original instructions
            if instructions is not None:
                self.instructions = original_instructions

        return result

def main():
    """Compare CodeAgent vs ChipletCodeAgent with real tools"""

    # Initialize model
    api_key = os.getenv("OPENAI_API_KEY")
    if not api_key:
        raise ValueError("Please set OPENAI_API_KEY environment variable")
    
    model = LiteLLMModel(
        model_id="openai/gpt-4o",
        api_key=api_key
    )

    # Create a wrapper around DuckDuckGo search to match our instruction's tool name
    class WebSearchTool(DuckDuckGoSearchTool):
        name = "web_search"  # Override name to match instructions
        description = "Search the web for information about companies and news"

    class ReportTool(Tool):
        name = "report"
        description = (
            "Use this tool to summarize the key information into a professional research report. Remember, you are generating a professional research report, not a list of facts from the web."
        )
        inputs = {
            "info": {
                "type": "string",
                "description": "Various information about the company, may include news, financial reports, products, competitors, etc.",
            }
        }
        output_type = "string"

        def forward(self, info: str) -> str:
            # Use LLM to generate a professional research report
            messages = [
                {
                    "role": "system",
                    "content": "You are a professional business analyst. Your task is to take raw information about a company and generate a well-structured, professional research report."
                },
                {
                    "role": "user", 
                    "content": f"Please analyze this information and create a professional research report:\n\n{info}"
                }
            ]
            
            model = LiteLLMModel(
                model_id="openai/gpt-4o",
                api_key=os.getenv("OPENAI_API_KEY")
            )
            
            response = model(messages)
            return response.content
    
    # Create tools
    web_search = WebSearchTool()
    report = ReportTool()

    tools = [web_search]

    # Test 1: Original CodeAgent (no instructions)
    print("\n=== Testing original CodeAgent (no instructions) ===")
    basic_agent = CodeAgent(
        tools=tools,
        model=model,
    )
    print("Running basic agent...")
    result = basic_agent.run(task="Research company Apple Inc")
    print(f"CodeAgent Result:\n{result}\n")

    # Test 2: ChipletCodeAgent (with instructions using @tool syntax)
    print("\n=== Testing ChipletCodeAgent (with instructions) ===")
    instructions = dedent("""
        Follow these specific steps - 
        1. First use @web_search to find the latest financial news about the company
        2. Then use @web_search again to find information about their products
        3. Also use @web_search to explore its competitors and potential challengers
        3. Finally, use the information above, use @report tool to summarize the key information 
        into a professional research report. Remember, you are generating a professional research report, 
        not a list of facts from the web.
        """).strip()

    chiplet_agent = ChipletCodeAgent(
        tools=[web_search, report],
        model=model,
        instructions=instructions
    )
    print("Running chiplet agent...")
    result = chiplet_agent.run(task="Research company Apple Inc")
    print(f"ChipletCodeAgent Result:\n{result}\n")

    # # Test 3: Same ChipletCodeAgent with different instructions
    # print("\n=== Testing ChipletCodeAgent with different instructions ===")
    # new_instructions = dedent("""
    #     For this research:
    #     1. Use @web_search to ONLY find news about the company's stock performance
    #     2. Format the response as a brief market analysis
    #     """).strip()
    
    # print("Running chiplet agent with new instructions...")
    # result = chiplet_agent.run(
    #     task="Research company Apple Inc",
    #     instructions=new_instructions
    # )
    # print(f"ChipletCodeAgent Result (new instructions):\n{result}")

    # # Test 4: Invalid tool reference (should raise error)
    # try:
    #     print("\n=== Testing invalid tool reference ===")
    #     invalid_instructions = "Use @nonexistent_tool to do something"
    #     chiplet_agent.run(
    #         task="Research company Apple Inc",
    #         instructions=invalid_instructions
    #     )
    # except InvalidToolReferenceError as e:
    #     print(f"Caught expected error: {e}")

if __name__ == "__main__":
    main()