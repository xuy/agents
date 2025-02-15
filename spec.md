Project Specification

I like how Hugging Face's smolagents library: it allows you to define a code agent. Behind the scene, it generates python code. 
You pass in a `task` parameter, as well as a `tools` parameter, which is a list of tools that the agent can use.
An LLM should be able to write the Python code and it can call the list of tools.

In practice, we started to experiment with a UI pattern where in addition to specify the tasks and tools, we can also specify the instructions for the agent.
This makes the agents behavior more consistent and easier to reason about. 

Here is an example of a task: 

If we want to do a company research, we could give it a `web_search` tool and a `summarize` tool. We could simply say, without detailed instructions: 

task: "Research company {company_name}"

tools: 
- web_search

Or, we could specify the instructions for the agent: 

instructions:
```
You first use `web_search` to find the latest news about a company. 
Then, you use `web_search` to also look for its latest financial report.
You may also use `web_search` to check out their website if there is one.
Finally, produce a report with the information you found in a professional manner.
```

Note that in the UI, we would "chip" those tools, so that it flows just like a natural text but user understand that those are tools they specifically want to use.
You can think of it as a guardrail, or that it is a natural extension of the classic workflow, except that we know use natural language to specify the flow.

My hypothesis is that this way of working will make it easier for users to reason about the agents' behavior, and for CodeAgent to generate the right code.

To make this work, I need to extend the Hugging Face Agents library to support this kind of instructions. 

I plan to extend the CodeAgent class so it can take in instructions, and then use an LLM to generate the right code.





