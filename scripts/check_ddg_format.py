"""
Quick script to see exactly what DuckDuckGoSearchResults returns
so we can fix source URL extraction.
"""
import sys
sys.path.insert(0, 'src')

from langchain_community.tools import DuckDuckGoSearchResults

tool = DuckDuckGoSearchResults(num_results=2)
result = tool.invoke("LangGraph python framework")

print("TYPE:", type(result))
print("---RESULT---")
print(repr(result[:500]))
