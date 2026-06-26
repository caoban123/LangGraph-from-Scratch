from typing import Annotated, Sequence, TypedDict, Literal
from dotenv import load_dotenv

from langchain_core.messages import (
    BaseMessage,
    ToolMessage,
    SystemMessage,
    HumanMessage,
)
from langchain_core.tools import tool
from langchain_google_genai import ChatGoogleGenerativeAI

from langgraph.graph.message import add_messages
from langgraph.graph import StateGraph, END
from langgraph.prebuilt import ToolNode


load_dotenv()


# Global document storage.
# Demo thì dùng được. App nhiều user thì nên đưa vào database/state riêng.
document_content = ""


class AgentState(TypedDict):
    messages: Annotated[Sequence[BaseMessage], add_messages]


@tool
def update(content: str) -> str:
    """Updates the document with the provided complete content."""
    global document_content

    document_content = content

    return (
        "Document has been updated successfully!\n\n"
        f"Current content:\n{document_content}"
    )


@tool
def save(filename: str) -> str:
    """Save the current document to a text file and finish the process.

    Args:
        filename: Name for the text file.
    """
    global document_content

    filename = filename.strip()

    if not filename:
        return "Error saving document: filename cannot be empty."

    if not filename.endswith(".txt"):
        filename = f"{filename}.txt"

    try:
        with open(filename, "w", encoding="utf-8") as file:
            file.write(document_content)

        print(f"\n💾 Document has been saved to: {filename}")

        return f"Document has been saved successfully to '{filename}'."

    except Exception as e:
        return f"Error saving document: {str(e)}"


tools = [update, save]

model = ChatGoogleGenerativeAI(
    model="gemini-2.5-flash",
    temperature=0,
).bind_tools(tools)


def get_message_text(message: BaseMessage) -> str:
    """
    Safely extract displayable text from a LangChain message.

    Gemini/LangChain may return:
    - plain string content
    - list of content blocks
    - .text property / method depending on version
    """

    text_attr = getattr(message, "text", None)

    if isinstance(text_attr, str):
        return text_attr

    if callable(text_attr):
        try:
            return text_attr()
        except TypeError:
            pass

    content = message.content

    if isinstance(content, str):
        return content

    if isinstance(content, list):
        parts = []

        for block in content:
            if isinstance(block, dict):
                if block.get("type") == "text":
                    parts.append(block.get("text", ""))
            elif isinstance(block, str):
                parts.append(block)

        return "\n".join(parts)

    return str(content)


def call_model(state: AgentState) -> AgentState:
    """
    Agent node:
    - receives current message history
    - adds system instruction
    - calls Gemini
    - returns only the NEW AI response

    Important:
    Because AgentState.messages uses add_messages,
    DO NOT return old messages again.
    """

    current_doc = document_content if document_content else "(empty)"

    system_prompt = SystemMessage(
        content=f"""
You are Drafter, a helpful writing assistant.

Your job is to help the user create, update, modify, and save a document.

Rules:
- If the user wants to create, update, rewrite, expand, shorten, or modify the document, call the update tool.
- When calling update, always pass the COMPLETE new document content, not only the changed part.
- If the user wants to save, finish, export, or write the document to a file, call the save tool.
- If the user asks a normal question, answer normally.
- Keep responses concise.

Current document content:
{current_doc}
"""
    )

    all_messages = [system_prompt] + list(state["messages"])

    response = model.invoke(all_messages)

    ai_text = get_message_text(response).strip()

    if ai_text:
        print(f"\n🤖 AI: {ai_text}")

    if getattr(response, "tool_calls", None):
        tool_names = [tool_call["name"] for tool_call in response.tool_calls]
        print(f"\n🔧 USING TOOLS: {tool_names}")

    return {"messages": [response]}


def route_after_model(state: AgentState) -> Literal["tools", "end"]:
    """
    Decide whether to execute tools.

    If the latest AI message contains tool calls, go to ToolNode.
    Otherwise, end this single graph turn and wait for next user input.
    """

    last_message = state["messages"][-1]

    if getattr(last_message, "tool_calls", None):
        return "tools"

    return "end"


def print_tool_messages(messages: Sequence[BaseMessage]) -> None:
    """Print only tool results from a list of new messages."""

    for message in messages:
        if isinstance(message, ToolMessage):
            print(f"\n🛠️ TOOL RESULT:\n{message.content}")


def document_was_saved(messages: Sequence[BaseMessage]) -> bool:
    """Check whether the save tool has successfully saved the document."""

    for message in reversed(messages):
        if isinstance(message, ToolMessage):
            content = str(message.content).lower()

            if (
                "document has been saved successfully" in content
                or "saved successfully" in content
            ):
                return True

    return False


graph = StateGraph(AgentState)

graph.add_node("agent", call_model)
graph.add_node("tools", ToolNode(tools))

graph.set_entry_point("agent")

graph.add_conditional_edges(
    "agent",
    route_after_model,
    {
        "tools": "tools",
        "end": END,
    },
)

graph.add_edge("tools", END)

app = graph.compile()


def run_document_agent() -> None:
    print("\n===== DRAFTER =====")
    print("\n🤖 AI: I'm ready to help you update a document. What would you like to create?")
    print("Type 'exit' or 'quit' to stop without saving.\n")

    state: AgentState = {"messages": []}

    while True:
        user_input = input("\nWhat would you like to do with the document? ").strip()

        if not user_input:
            continue

        if user_input.lower() in {"exit", "quit"}:
            print("\n===== DRAFTER STOPPED WITHOUT SAVING =====")
            break

        print(f"\n👤 USER: {user_input}")

        user_message = HumanMessage(content=user_input)

        state = {
            "messages": list(state["messages"]) + [user_message]
        }

        old_message_count = len(state["messages"])

        state = app.invoke(state)

        new_messages = state["messages"][old_message_count:]

        print_tool_messages(new_messages)

        if document_was_saved(new_messages):
            print("\n===== DRAFTER FINISHED =====")
            break


if __name__ == "__main__":
    run_document_agent()