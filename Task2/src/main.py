
from agent import agent

def main():
    print("\nNexusAI Investigation Agent")
    print("=" * 40)
    print("Ask questions about your documents.")
    print("Type 'exit' to quit.\n")

    while True:
        question = input("You: ").strip()

        if question.lower() in ["exit", "quit"]:
            print("Investigation ended.")
            break

        if not question:
            continue

        print("\nInvestigating...\n")

        try:
            response = agent.invoke({
                "messages": [
                    {"role": "user", "content": question}
                ]
            })

            answer = response["messages"][-1].content
            print(f"Agent: {answer}\n")

        except Exception as e:
            print(f"Error: {e}\n")


if __name__ == "__main__":
    main()
