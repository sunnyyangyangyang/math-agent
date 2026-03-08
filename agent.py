import os
import re
import sys
import base64
import subprocess
import datetime
from collections import Counter
from openai import OpenAI
from typing import List, Dict, Any

# ==========================================
# 0. 全局日志目录初始化 (宿主机落盘)
# ==========================================
RUN_ID = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
# 获取当前脚本文件所在的绝对路径
SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))

# 使用 SCRIPT_DIR 代替 os.getcwd()
LOG_DIR = os.path.join(SCRIPT_DIR, f"aimo_logs_{RUN_ID}")
os.makedirs(LOG_DIR, exist_ok=True)
print(f"📁 本次运行的 Log (代码和草图) 将持久化保存在: {LOG_DIR}\n")
print(f"🛡️  已启用系统级沙箱 (systemd-run), 依托 tmpfs 进行内存隔离计算。\n")

class TokenLimitExceeded(Exception):
    pass

# ==========================================
# 1. 模拟 RAG (检索竞赛书 Hints)
# ==========================================
def query_competition_books_rag(problem_text):
    return """
    【RAG 检索结果】
    1. 几何直觉：如果题目没有提供图片，极其建议你先尝试在坐标系中赋予特定值，用 matplotlib 画出图形并保存为 'draft.png'，观察图形结构。
    2. 解析验证：观察完图形后，一定要用 sympy.geometry 或代数方程进行严格推导。
    """

# ==========================================
# 2. Systemd Level-2 沙箱执行器 (全内存 tmpfs 架构)
# ==========================================
def execute_python_code_with_vision(code_str, cand_idx, turn, timeout=20):
    """
    通过 systemd-run 创建绝对安全的瞬态(transient)计算容器。
    完全在 tmpfs 内存中运行代码和生成图片，宿主硬盘绝对安全。
    """
    # 【修复重点 1】：哪怕外部人为清理了日志文件夹，这里也能在写盘前强制重生它，告别 FileNotFoundError
    os.makedirs(LOG_DIR, exist_ok=True)
    
    log_prefix = os.path.join(LOG_DIR, f"cand_{cand_idx}_turn_{turn}")
    py_filename = f"{log_prefix}.py"
    png_filename = f"{log_prefix}.png"

    # --- 组装沙箱内执行的 Python Wrapper ---
    wrapped_code = f"""
import os
import sys
import base64
import atexit

# 解决只读沙箱下 matplotlib 字体缓存写入失败的问题
os.environ['MPLCONFIGDIR'] = '/tmp'

import matplotlib
matplotlib.use('Agg')

def export_image_on_exit():
    sys.stdout.flush()
    if os.path.exists('draft.png'):
        try:
            with open('draft.png', 'rb') as f:
                b64_data = base64.b64encode(f.read()).decode('utf-8')
                print('\\n---IMAGE_B64_START---')
                print(b64_data)
                print('---IMAGE_B64_END---')
        except Exception as e:
            print(f"\\n[系统报错] 图片编码失败: {{e}}")
    sys.stdout.flush()

# 注册退出钩子：无论下面 AI 代码正常跑完还是中途报错，退出时都会强制执行传图逻辑！
atexit.register(export_image_on_exit)

# --- AI GENERATED CODE START ---
{code_str}
# --- AI GENERATED CODE END ---
"""
    
    # 宿主机 Log：保存大模型的原始代码和 Wrapper（供复盘）
    with open(py_filename, 'w', encoding='utf-8') as f:
        f.write(wrapped_code)

    # --- Systemd-run 沙箱核心参数配置 ---
    cmd =[
        "systemd-run",
        "--user",               
        "--wait",               
        "--quiet",              
        "--collect",            
        "-p", "ProtectSystem=strict",   
        "-p", "ProtectHome=read-only",  
        "-p", "PrivateTmp=yes",         
        "-p", "PrivateDevices=yes",     
        "-p", "PrivateNetwork=yes",     
        "-p", "NoNewPrivileges=yes",    
        "-p", "MemoryMax=2G",           
        "-p", "WorkingDirectory=/tmp",  
        sys.executable, "-"             
    ]

    try:
        result = subprocess.run(cmd, input=wrapped_code, capture_output=True, text=True, timeout=timeout)
        output = result.stdout
        
        if result.stderr:
            output += "\n[沙箱 Standard Error]:\n" + result.stderr
            
        generated_image_b64 = None

        b64_match = re.search(r'---IMAGE_B64_START---\s*(.*?)\s*---IMAGE_B64_END---', output, re.DOTALL)
        
        if b64_match:
            generated_image_b64 = b64_match.group(1).strip()
            
            output = re.sub(r'---IMAGE_B64_START---.*?---IMAGE_B64_END---', '', output, flags=re.DOTALL).strip()

            try:
                with open(png_filename, "wb") as f:
                    f.write(base64.b64decode(generated_image_b64))
                output += f"\n\n[系统提示]: 成功在沙箱中生成了草图 draft.png，已将其作为视觉输入提供给你进行下一步观察。"
            except Exception as e:
                output += f"\n\n[系统报错]: 宿主机解码保存草图失败: {str(e)}"

        return output.strip()[:2000], generated_image_b64

    except subprocess.TimeoutExpired:
        return "执行超时 (Timeout). 被系统强制杀死，可能存在死循环。", None
    except Exception as e:
        return f"系统沙箱执行挂载失败: {str(e)}", None

# ==========================================
# 3. 增强版 Prompt
# ==========================================
SYSTEM_PROMPT = """你是一个顶级的国际数学奥林匹克(AIMO)解题 AI。
因为 AIMO 只有纯文本题目，解题策略如下：
1. 阅读【题目文本】和【RAG Hints】。
2. 【画草图阶段】：如果是几何题，你必须先写一段 Python 代码 (使用 matplotlib)，建立坐标系画出图形，并将其**保存为 'draft.png'**。
3. 系统会在一个安全的隔离沙箱内运行你的代码，并将生成的图片发回给你。
4. 【观察与严格求解】：请用你的视觉能力观察这张图，建立直觉。然后，再次编写严格的 Python 代数代码计算精确结果。
5. 所有 Python 代码必须包在 ```python\n...\n``` 中。
6. 将绝对确定的答案放在 \\boxed{} 中输出。
"""

# ==========================================
# 4. 单次推理流 
# ==========================================
def solve_single_attempt(problem_text, rag_hints, client, model_name, temperature, cand_idx, max_turns=8):
    messages: List[Dict[str, Any]] =[
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": f"题目描述: {problem_text}\n\n{rag_hints}\n\n请开始你的解答，建议先画图保存为 draft.png："}
    ]
    total_generated_tokens = 0  
    
    for turn in range(max_turns):
        response = client.chat.completions.create(
            model=model_name,
            messages=messages,
            temperature=temperature
        )
        
        if response.usage:
            total_tokens = response.usage.total_tokens
            total_generated_tokens += response.usage.completion_tokens
        else:
            total_tokens = len(str(messages)) // 3
            total_generated_tokens += len(response.choices[0].message.content or "") // 3

        print(f"[Turn {turn+1}] 消耗统计: 当前上下文={total_tokens} tokens | 累计生成={total_generated_tokens} tokens")
        
        # 【修复重点 2】：Token 超限阻断阈值从 15000 提升到 20000 
        if total_tokens > 20000 or total_generated_tokens > 20000:
            raise TokenLimitExceeded(f"Token超限 (上下文: {total_tokens}, 累计生成: {total_generated_tokens})")

        reply = response.choices[0].message.content
        messages.append({"role": "assistant", "content": reply})
        
        code_match = re.search(r'```python\n(.*?)\n```', reply, re.DOTALL)
        if code_match:
            code = code_match.group(1)
            print(f"[Turn {turn+1}] ⚙️ 正在系统隔离沙箱中安全执行代码...")
            
            exec_text, image_b64 = execute_python_code_with_vision(code, cand_idx=cand_idx, turn=turn+1)
            
            feedback_content: List[Dict[str, Any]] =[
                {"type": "text", "text": f"终端执行结果:\n{exec_text}\n请继续推理，或者给出最终 \\boxed{{答案}}"}
            ]
            
            if image_b64:
                print(f"      👀 系统已从沙箱中捕捉到草图，并作为视觉流回传！")
                feedback_content.insert(0, {
                    "type": "image_url",
                    "image_url": {"url": f"data:image/jpeg;base64,{image_b64}"}
                })
            
            messages.append({"role": "user", "content": feedback_content})
        else:
            break
            
    last_message = messages[-1]
    if isinstance(last_message["content"], list):
        final_reply = last_message["content"][0]["text"]
    else:
        final_reply = last_message["content"]
        
    if last_message["role"] == "user": 
        prev_message = messages[-2]
        final_reply = prev_message["content"] if isinstance(prev_message["content"], str) else prev_message["content"][0]["text"]
        
    answer_match = re.search(r'\\boxed{([^}]+)}', final_reply)
    if answer_match:
        return answer_match.group(1).strip()
    return None

# ==========================================
# 5. 主控 (带重试机制)
# ==========================================
def aimo_self_draw_pipeline(problem_text, client, model_name="qwen-vl-max", num_candidates=5):
    rag_hints = query_competition_books_rag(problem_text)
    
    temperatures =[0.2, 0.4] 
    candidates = min(num_candidates, len(temperatures))
    answers =[]
    
    for i in range(candidates):
        temp = temperatures[i]
        ans = None
        cand_idx = i + 1 
        MAX_RETRIES = 3 
        
        for retry in range(MAX_RETRIES):
            print(f"\n--- 🎲 开始采样 Candidate {cand_idx}/{candidates} (Temperature={temp})[尝试 {retry+1}/{MAX_RETRIES}] ---")
            try:
                ans = solve_single_attempt(problem_text, rag_hints, client, model_name, temp, cand_idx=cand_idx, max_turns=8)
                break 
            except TokenLimitExceeded as e:
                print(f"  ⚠️ 触发阻断: {str(e)}。强制重试 (Fail and Restart)...")
            except Exception as e:
                print(f"  ⚠️ 发生未知错误: {str(e)}。准备重试...")
        
        if ans:
            print(f"  ✅ 采样 {cand_idx} 最终提取到答案: {ans}")
            answers.append(ans)
        else:
            print(f"  ❌ 采样 {cand_idx} 最终失败")
            
    if not answers:
        return "未能提取出任何有效答案。"
        
    vote_counter = Counter(answers)
    final_answer, votes = vote_counter.most_common(1)[0]
    
    print("\n==============================")
    print("📊 【多数投票统计结果】")
    for ans, count in vote_counter.items():
        print(f"答案 '{ans}': {count} 票")
    print(f"\n🏆 最终采纳答案: {final_answer}")
    print("==============================")
    return final_answer

if __name__ == "__main__":
    client = OpenAI(api_key="EMPTY", base_url="http://127.0.0.1:1234/v1")
    sample_problem = "integral of x from 0 to 1 expressed in fraction number"
    aimo_self_draw_pipeline(sample_problem, client, model_name="qwen-vl-max", num_candidates=5)