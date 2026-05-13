import os
import gradio as gr
import requests
import json
import logging
import re
import uuid
from datetime import datetime
from dotenv import load_dotenv

load_dotenv()

logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(name)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)

BACKEND_URL = "http://localhost:8012"
HEADERS = {"Content-Type": "application/json"}
STREAM_ENABLED = True

# 内存存储（重启丢失，生产环境应替换为数据库）
users_db = {}
user_id_map = {}


def generate_unique_user_id(username):
    if username not in user_id_map:
        user_id = str(uuid.uuid4())
        while user_id in user_id_map.values():
            user_id = str(uuid.uuid4())
        user_id_map[username] = user_id
    return user_id_map[username]


def generate_unique_conversation_id(username):
    return f"{username}_{uuid.uuid4()}"


def deep_copy_history(history_list):
    """深拷贝聊天历史，切断 Gradio 浅拷贝的内存引用。"""
    if not history_list:
        return []
    return [list(item) for item in history_list]


def send_message(user_message, history, user_id, conversation_id, username):
    new_history = [list(item) for item in history] if history else []
    new_history.append(["user", user_message])
    new_history.append(["assistant", "💭 正在思考..."])
    yield new_history, new_history

    data = {
        "messages": [{"role": "user", "content": user_message}],
        "stream": STREAM_ENABLED,
        "userId": user_id,
        "conversationId": conversation_id,
    }

    # 自动用首条消息设置会话标题
    if username and conversation_id:
        if username in users_db and conversation_id in users_db[username]["conversations"]:
            if not users_db[username]["conversations"][conversation_id].get("title_set", False):
                new_title = user_message[:20] if len(user_message) > 20 else user_message
                users_db[username]["conversations"][conversation_id]["title"] = new_title
                users_db[username]["conversations"][conversation_id]["title_set"] = True

    if STREAM_ENABLED:
        assistant_response = ""
        try:
            with requests.post(
                f"{BACKEND_URL}/v1/chat/completions",
                headers=HEADERS,
                data=json.dumps(data),
                stream=True,
            ) as response:
                buffer = ""
                for chunk in response.iter_content(chunk_size=None):
                    if not chunk:
                        continue
                    buffer += chunk.decode('utf-8', errors='replace')

                    # SSE 消息以 \n\n 分隔
                    while "\n\n" in buffer:
                        message, buffer = buffer.split("\n\n", 1)
                        for line in message.split("\n"):
                            line = line.strip()
                            if not line or line.startswith(":"):
                                continue
                            if line.startswith("data: "):
                                json_str = line[6:]  # 去掉 "data: " 前缀
                            elif line.startswith("data:"):
                                json_str = line[5:]
                            else:
                                continue

                            if not json_str or not json_str.startswith('{'):
                                continue

                            try:
                                response_data = json.loads(json_str)

                                if response_data.get('object') == 'chat.status':
                                    assistant_response = response_data.get('status', '')
                                    new_history[-1] = ["assistant", assistant_response]
                                    yield new_history, new_history
                                    continue

                                if 'choices' in response_data and len(response_data['choices']) > 0:
                                    choice = response_data['choices'][0]
                                    if 'delta' in choice and 'content' in choice['delta']:
                                        content = choice['delta']['content']
                                        if "正在" in assistant_response and "..." in assistant_response:
                                            assistant_response = content
                                        else:
                                            assistant_response += content
                                        new_history[-1] = ["assistant", assistant_response]
                                        yield new_history, new_history
                                    if choice.get('finish_reason') == "stop":
                                        break
                            except json.JSONDecodeError:
                                continue

            if not assistant_response:
                new_history[-1] = ["assistant", "未收到完整响应。"]
        except requests.RequestException as e:
            logger.error(f"Streaming request failed: {e}")
            new_history[-1] = ["assistant", "请求失败，请稍后再试。"]
    else:
        try:
            response = requests.post(f"{BACKEND_URL}/v1/chat/completions", headers=HEADERS, data=json.dumps(data))
            response_json = response.json()
            assistant_content = response_json['choices'][0]['message']['content']
            formatted_text = re.sub(r'💭', '**思考过程**：\n', assistant_content)
            formatted_text = re.sub(r'🫡', '\n\n**最终回复**：\n', formatted_text)
            new_history[-1] = ["assistant", formatted_text.strip()]
        except Exception:
            new_history[-1] = ["assistant", "请求失败，请稍后再试。"]

    # 流结束后持久化到内存（深拷贝防污染）
    if username and conversation_id and username in users_db and conversation_id in users_db[username]["conversations"]:
        users_db[username]["conversations"][conversation_id]["history"] = [list(item) for item in new_history]

    yield new_history, new_history


def register(username, password):
    if username in users_db:
        return "用户名已存在！"
    user_id = generate_unique_user_id(username)
    users_db[username] = {"password": password, "user_id": user_id, "conversations": {}}
    return "注册成功！请关闭弹窗并登录。"


def login(username, password):
    if username in users_db and users_db[username]["password"] == password:
        user_id = users_db[username]["user_id"]
        conversation_id = generate_unique_conversation_id(username)
        create_time = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        users_db[username]["conversations"][conversation_id] = {
            "history": [],
            "title": "创建新的聊天",
            "create_time": create_time,
            "title_set": False,
        }
        return True, username, user_id, conversation_id, "登录成功！"
    return False, None, None, None, "用户名或密码错误！"


def new_conversation(username):
    if username not in users_db:
        return "请先登录！", None
    conversation_id = generate_unique_conversation_id(username)
    create_time = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    users_db[username]["conversations"][conversation_id] = {
        "history": [],
        "title": "创建新的聊天",
        "create_time": create_time,
        "title_set": False,
    }
    return "新会话创建成功！", conversation_id


def get_conversation_list(username):
    if username not in users_db or not users_db[username]["conversations"]:
        return ["请选择历史会话"]
    conv_list = []
    for conv_id, details in users_db[username]["conversations"].items():
        title = details.get("title", "未命名会话")
        create_time = details.get("create_time", datetime.now().strftime("%Y-%m-%d %H:%M:%S"))
        conv_list.append(f"{title} - {create_time}")
    return ["请选择历史会话"] + conv_list


def extract_conversation_id(selected_option, username):
    if selected_option == "请选择历史会话" or username not in users_db:
        return None
    for conv_id, details in users_db[username]["conversations"].items():
        title = details.get("title", "未命名会话")
        create_time = details.get("create_time", "")
        if f"{title} - {create_time}" == selected_option:
            return conv_id
    return None


def load_conversation(username, selected_option):
    if selected_option == "请选择历史会话" or username not in users_db:
        return []
    conversation_id = extract_conversation_id(selected_option, username)
    if conversation_id in users_db[username]["conversations"]:
        return deep_copy_history(users_db[username]["conversations"][conversation_id]["history"])
    return []


# ========== 文档管理 API 调用 ==========

def fetch_doc_list():
    """从后端获取文档列表，返回格式化字符串和原始数据。"""
    try:
        resp = requests.get(f"{BACKEND_URL}/v1/documents/list", timeout=10)
        if resp.status_code == 200:
            docs = resp.json().get("documents", [])
            if not docs:
                return "暂无已上传的文档", []
            lines = []
            for d in docs:
                lines.append(f"- {d['filename']}  |  {d['chunk_count']} 块  |  {d['upload_time']}")
            return "\n".join(lines), docs
        return "获取文档列表失败", []
    except Exception as e:
        return f"连接后端失败: {e}", []


def delete_doc_by_id(doc_id):
    """调用后端删除指定文档。"""
    try:
        resp = requests.delete(f"{BACKEND_URL}/v1/documents/{doc_id}", timeout=30)
        if resp.status_code == 200:
            return f"删除成功: {resp.json().get('deleted', doc_id)}"
        logger.error(f"删除失败: status={resp.status_code}, body={resp.text}")
        return f"删除失败({resp.status_code}): {resp.text}"
    except requests.ConnectionError:
        return "连接后端失败，请确认服务已启动"
    except Exception as e:
        logger.error(f"删除出错: {e}")
        return f"删除出错: {e}"


# ========== Gradio UI ==========

with gr.Blocks(title="聊天助手", css="""
    .login-container { max-width: 400px; margin: 0 auto; padding-top: 100px; }
    .modal { position: fixed; top: 20%; left: 50%; transform: translateX(-50%); background: white; padding: 20px; max-width: 500px; box-shadow: 0 4px 8px rgba(0,0,0,0.2); border-radius: 8px; z-index: 1000; }
    .chat-area { padding: 20px; height: 80vh; }
    .header { display: flex; justify-content: space-between; align-items: center; padding: 10px; }
    .header-btn { margin-left: 10px; padding: 5px 10px; font-size: 14px; }
""") as demo:
    logged_in = gr.State(False)
    current_user = gr.State(None)
    current_user_id = gr.State(None)
    current_conversation = gr.State(None)
    chatbot_history = gr.State([])
    conversation_title = gr.State("创建新的聊天")

    # 登录页
    with gr.Column(visible=True, elem_classes="login-container") as login_page:
        gr.Markdown("## 聊天助手")
        login_username = gr.Textbox(label="用户名", placeholder="请输入用户名")
        login_password = gr.Textbox(label="密码", placeholder="请输入密码", type="password")
        with gr.Row():
            login_button = gr.Button("登录", variant="primary")
            register_button = gr.Button("注册", variant="secondary")
        login_output = gr.Textbox(label="结果", interactive=False)

    # 聊天页
    with gr.Column(visible=False) as chat_page:
        with gr.Row(elem_classes="header"):
            welcome_text = gr.Markdown("### 欢迎，")
            with gr.Row():
                new_conv_button = gr.Button("新建会话", elem_classes="header-btn", variant="secondary")
                history_button = gr.Button("历史会话", elem_classes="header-btn", variant="secondary")
                upload_button = gr.Button("上传文档", elem_classes="header-btn", variant="secondary")
                doc_manage_button = gr.Button("文档管理", elem_classes="header-btn", variant="secondary")
                logout_button = gr.Button("退出登录", elem_classes="header-btn", variant="secondary")
        with gr.Column(elem_classes="chat-area"):
            title_display = gr.Markdown("## 会话标题", elem_id="title-display")
            chatbot = gr.Chatbot(label="聊天对话", height=450)
            with gr.Row():
                message = gr.Textbox(label="消息", placeholder="输入消息并按 Enter 发送", scale=8, container=False)
                send = gr.Button("发送", scale=2)

    # 注册弹窗
    with gr.Column(visible=False, elem_classes="modal") as register_modal:
        reg_username = gr.Textbox(label="用户名", placeholder="请输入用户名")
        reg_password = gr.Textbox(label="密码", placeholder="请输入密码", type="password")
        with gr.Row():
            reg_button = gr.Button("提交注册", variant="primary")
            close_button = gr.Button("关闭", variant="secondary")
        reg_output = gr.Textbox(label="结果", interactive=False)

    # 历史会话弹窗
    with gr.Column(visible=False, elem_classes="modal") as history_modal:
        gr.Markdown("### 会话历史")
        conv_dropdown = gr.Dropdown(label="选择历史会话", choices=["请选择历史会话"], value="请选择历史会话")
        load_conv_button = gr.Button("加载会话", variant="primary")
        close_history_button = gr.Button("关闭", variant="secondary")

    # 上传文档弹窗
    with gr.Column(visible=False, elem_classes="modal") as upload_modal:
        gr.Markdown("### 上传知识库文档")
        gr.Markdown("支持 PDF、TXT 格式")
        file_input = gr.File(label="选择文件", file_types=[".pdf", ".txt"])
        upload_status = gr.Textbox(label="上传状态", interactive=False)
        with gr.Row():
            upload_confirm = gr.Button("确认上传", variant="primary")
            close_upload_button = gr.Button("关闭", variant="secondary")

    # 文档管理弹窗
    with gr.Column(visible=False, elem_classes="modal") as doc_manage_modal:
        gr.Markdown("### 知识库文档管理")
        doc_list_display = gr.Textbox(label="已上传文档", interactive=False, lines=5, max_lines=10)
        doc_dropdown = gr.Dropdown(label="选择要删除的文档", choices=[], interactive=True)
        doc_manage_status = gr.Textbox(label="操作状态", interactive=False)
        with gr.Row():
            refresh_docs_button = gr.Button("刷新列表", variant="secondary")
            delete_doc_button = gr.Button("删除选中文档", variant="stop")
            close_doc_manage_button = gr.Button("关闭", variant="secondary")

    # ========== 事件处理函数 ==========

    def show_register_modal():
        return gr.update(visible=True)

    def hide_register_modal():
        return gr.update(visible=False)

    def show_history_modal(username):
        return gr.update(visible=True), gr.update(choices=get_conversation_list(username), value="请选择历史会话")

    def hide_history_modal():
        return gr.update(visible=False)

    def show_upload_modal():
        return gr.update(visible=True), ""

    def hide_upload_modal():
        return gr.update(visible=False)

    def upload_file(file):
        if file is None:
            return "请先选择文件"
        try:
            filename = os.path.basename(file.name)
            with open(file.name, 'rb') as f:
                resp = requests.post(
                    f"{BACKEND_URL}/v1/documents/upload",
                    files={"file": (filename, f)},
                    timeout=300,
                )
            if resp.status_code == 200:
                data = resp.json()
                return f"上传成功！文件: {data['filename']}, 切分块数: {data['chunks']}"
            return f"上传失败: {resp.text}"
        except requests.Timeout:
            return "上传超时，文件可能过大，请稍后重试"
        except Exception as e:
            return f"上传出错: {str(e)}"

    def show_doc_manage_modal():
        text, docs = fetch_doc_list()
        choices = [f"{d['filename']} ({d['doc_id']})" for d in docs] if docs else []
        return gr.update(visible=True), text, gr.update(choices=choices, value=None), ""

    def hide_doc_manage_modal():
        return gr.update(visible=False)

    def refresh_doc_list():
        text, docs = fetch_doc_list()
        choices = [f"{d['filename']} ({d['doc_id']})" for d in docs] if docs else []
        return text, gr.update(choices=choices, value=None), "已刷新"

    def delete_selected_doc(selected):
        if not selected:
            return "请先选择要删除的文档", gr.update(), gr.update()
        # 从 "filename (doc_id)" 格式中提取 doc_id
        match = re.search(r'\((\w+)\)$', selected)
        if not match:
            return "无法解析文档 ID", gr.update(), gr.update()
        doc_id = match.group(1)
        result = delete_doc_by_id(doc_id)
        # 刷新列表
        text, docs = fetch_doc_list()
        choices = [f"{d['filename']} ({d['doc_id']})" for d in docs] if docs else []
        return result, text, gr.update(choices=choices, value=None)

    def logout():
        return (False, None, None, gr.update(visible=True), gr.update(visible=False),
                "已退出登录", deep_copy_history([]), None, deep_copy_history([]), "创建新的聊天")

    def update_welcome_text(username):
        return gr.update(value=f"### 欢迎，{username}")

    def update_title_display(title):
        return gr.update(value=f"## {title}")

    # ========== 事件绑定 ==========

    register_button.click(show_register_modal, None, register_modal)
    close_button.click(hide_register_modal, None, register_modal)
    reg_button.click(register, [reg_username, reg_password], reg_output)

    login_button.click(
        login, [login_username, login_password],
        [logged_in, current_user, current_user_id, current_conversation, login_output]
    ).then(
        lambda logged: (gr.update(visible=not logged), gr.update(visible=logged)),
        [logged_in], [login_page, chat_page]
    ).then(
        update_welcome_text, [current_user], welcome_text
    ).then(
        lambda username, conv_id: deep_copy_history(
            users_db[username]["conversations"][conv_id]["history"]
        ) if username and conv_id else deep_copy_history([]),
        [current_user, current_conversation], chatbot_history
    ).then(
        lambda username, conv_id: users_db[username]["conversations"][conv_id].get(
            "title", "创建新的聊天"
        ) if username and conv_id else "创建新的聊天",
        [current_user, current_conversation], conversation_title
    ).then(
        update_title_display, [conversation_title], title_display
    )

    logout_button.click(
        logout, None,
        [logged_in, current_user, current_user_id, login_page, chat_page,
         login_output, chatbot, current_conversation, chatbot_history, conversation_title]
    )

    history_button.click(show_history_modal, [current_user], [history_modal, conv_dropdown])
    close_history_button.click(hide_history_modal, None, history_modal)

    # 上传文档事件
    upload_button.click(show_upload_modal, None, [upload_modal, upload_status])
    close_upload_button.click(hide_upload_modal, None, upload_modal)
    upload_confirm.click(
        upload_file, [file_input], upload_status
    ).then(
        lambda status: "上传中，请稍候..." if not status else status,
        [upload_status], upload_status
    )

    # 文档管理事件
    doc_manage_button.click(
        show_doc_manage_modal, None,
        [doc_manage_modal, doc_list_display, doc_dropdown, doc_manage_status]
    )
    close_doc_manage_button.click(hide_doc_manage_modal, None, doc_manage_modal)
    refresh_docs_button.click(
        refresh_doc_list, None,
        [doc_list_display, doc_dropdown, doc_manage_status]
    )
    delete_doc_button.click(
        delete_selected_doc, [doc_dropdown],
        [doc_manage_status, doc_list_display, doc_dropdown]
    )

    new_conv_button.click(
        new_conversation, [current_user], [login_output, current_conversation]
    ).then(
        lambda: deep_copy_history([]), None, chatbot
    ).then(
        lambda: deep_copy_history([]), None, chatbot_history
    ).then(
        lambda: "创建新的聊天", None, conversation_title
    ).then(
        update_title_display, [conversation_title], title_display
    )

    load_conv_button.click(
        load_conversation, [current_user, conv_dropdown], chatbot
    ).then(
        load_conversation, [current_user, conv_dropdown], chatbot_history
    ).then(
        lambda user, conv: extract_conversation_id(conv, user),
        [current_user, conv_dropdown], current_conversation
    ).then(
        lambda username, conv: users_db[username]["conversations"][extract_conversation_id(conv, username)].get(
            "title", "创建新的聊天"
        ) if username and conv else "创建新的聊天",
        [current_user, conv_dropdown], conversation_title
    ).then(
        update_title_display, [conversation_title], title_display
    ).then(
        hide_history_modal, None, history_modal
    )

    _get_title = lambda username, conv_id: users_db[username]["conversations"][conv_id].get(
        "title", "创建新的聊天"
    ) if username and conv_id else "创建新的聊天"

    send.click(
        send_message, [message, chatbot_history, current_user_id, current_conversation, current_user],
        [chatbot, chatbot_history]
    ).then(
        _get_title, [current_user, current_conversation], conversation_title
    ).then(
        update_title_display, [conversation_title], title_display
    ).then(
        lambda: "", None, message
    )

    message.submit(
        send_message, [message, chatbot_history, current_user_id, current_conversation, current_user],
        [chatbot, chatbot_history]
    ).then(
        _get_title, [current_user, current_conversation], conversation_title
    ).then(
        update_title_display, [conversation_title], title_display
    ).then(
        lambda: "", None, message
    )

if __name__ == "__main__":
    demo.launch(server_name="127.0.0.1", server_port=7860)
