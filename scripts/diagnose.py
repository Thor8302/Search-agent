import sys
import traceback

sys.path.insert(0, 'src')

steps = [
    ('config', 'from agent.config import settings; print(settings.llm_provider, settings.search_provider)'),
    ('state',  'from agent.state import AgentState; print("AgentState OK")'),
    ('tools',  'from agent.tools import get_tools; t=get_tools(); print("tool:", t[0].name)'),
    ('nodes',  'from agent.nodes import agent_node, tool_node, report_node; print("nodes OK")'),
    ('graph',  'from agent.graph import build_graph; g=build_graph(); print("graph compiled OK")'),
]

for name, code in steps:
    try:
        exec(code)
        print(f'[OK]   {name}')
    except Exception as e:
        print(f'[FAIL] {name}: {type(e).__name__}: {e}')
        traceback.print_exc()
        break
