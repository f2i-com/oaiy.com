# A model's own tools

Some language models were trained to work with particular tools: one knows `bash` and `private_browser`, where OAIY's
Agent says `sandbox_shell` and `browser`. A **tool set** gives such a model the tools it knows, by the names it knows.
Each one runs the tool of OAIY's that does the same.

A tool set is a list, and nothing more. It carries nothing to run, and it cannot do anything OAIY's Agent could not:
the sandbox, `/internet`, Plan Mode, your approval of a form and every other check hold as they do for OAIY's own names.

## Which tools a model gets

OAIY goes by the first of these that says something:

1. **What you chose in Engines.** Language models → the model → *Tools the Agent offers it*: by itself, OAIY's own, a
   set OAIY brings, or a list of your own (a `.json` file).
2. **A file beside the weights**, `oaiy-tools.json`, where the model's makers (or you) put one.
3. **The model's name.** OAIY brings a set for Ajax, so any model called Ajax gets it, in Ollama or LM Studio too.
4. **OAIY's own tools.**

A list that cannot be read is said once in the Agent's conversation, and the model then has OAIY's own tools.

The sets are for the Agent's own work: your conversations, its helpers and the tasks of flows. Phone calls, texts and
apps have tools of their own and keep them.

## Writing a list

Save this as `oaiy-tools.json` in the folder of the model's weights:

```json
{
  "name": "kite",
  "notes": "Work in small steps. Read a file before you change it.",
  "sampling": { "temperature": 0.7, "top_p": 0.9, "coding": { "temperature": 0.5 } },
  "others": true,
  "tools": [
    {
      "name": "shell",
      "description": "Run a command in the project's sandbox.",
      "parameters": {
        "type": "object",
        "required": ["cmd"],
        "properties": { "cmd": { "type": "string" } }
      },
      "runs": "sandbox_shell",
      "rename": { "cmd": "command" }
    },
    {
      "name": "python",
      "description": "Run Python.",
      "parameters": { "type": "object", "properties": { "code": { "type": "string" } } },
      "runs": "code_run",
      "set": { "language": "python" }
    },
    {
      "name": "files",
      "description": "action: list or read, of a path.",
      "parameters": {
        "type": "object",
        "properties": { "action": { "type": "string", "enum": ["list", "read"] }, "path": { "type": "string" } }
      },
      "by": "action",
      "runs": "list_files",
      "cases": { "read": { "runs": "read_file" } }
    }
  ]
}
```

| Key | What it is |
| --- | --- |
| `name` | What the set is called. |
| `notes` | Added to the model's instructions. Optional. |
| `sampling` | The `temperature` and `top_p` the model is to be asked with, and under `coding` what is different while it builds an app or a web page. Optional; only servers on your own computers are asked. |
| `others` | `false` keeps the model to this list. Otherwise it can also find and run OAIY's other tools (pictures, video, apps, OAIY itself) with `find_tools` and `use_tool`. |
| `tools[].name`, `description`, `parameters` | What the model sees. `parameters` is a JSON Schema of an object. |
| `tools[].runs` | The tool of OAIY's that runs it. |
| `tools[].rename` | The model's argument → OAIY's. Any other argument goes by its own name. |
| `tools[].set` | Arguments it is always given. |
| `tools[].by`, `cases` | An argument whose value picks another `runs`, `rename` or `set`. |

A list has at most 64 tools and 64 KB. A tool whose OAIY tool is not there now (the browser, with no desktop to open
one) is left out of what the model is offered.

To see OAIY's tools and what each takes, ask the Agent: "List all your tools with find_tools."

## Ajax 9B

Ajax is in Engines → Add a model. It is a fine-tune of Qwen3.5 9B that its makers trained for the tools of their own
app, Odysseus, and comes as the base weights, an adapter and a vision projector. OAIY loads all three.

OAIY's set for it covers running commands and Python, searching the web, reading pages, using a browser, reading,
writing, editing and finding files, looking at pictures, and keeping a plan. Odysseus's other tools (its mail,
calendar, notes and so on) have no counterpart by those names here: the model finds OAIY's own with `find_tools`.
