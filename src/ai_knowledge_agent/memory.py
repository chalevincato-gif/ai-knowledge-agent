conversation = []


def add_message(role: str, content: str):
    conversation.append({
        "role": role,
        "content": content
    })


def get_messages():
    return conversation.copy()


def clear():
    conversation.clear()


if __name__ == "__main__":
    add_message("user", "Hello")
    add_message("assistant", "Hi!")

    print(get_messages())

    clear()

    print(get_messages())