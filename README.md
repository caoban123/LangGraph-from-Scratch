# LangGraph-from-Scratch: Học và Thực hành AI Agents

Chào mừng bạn đến với kho lưu trữ (repository) học tập và thực hành xây dựng **AI Agent** sử dụng hệ sinh thái **LangGraph** và **LangChain**. Dự án này được thiết kế và thực hiện trong quá trình tự học, lấy cảm hứng và tham khảo trực tiếp từ khóa học hữu ích trên YouTube: [LangGraph Tutorial Video](https://www.youtube.com/watch?v=jGg_1h0qzaM&t=1995s).


Mục tiêu chính của dự án là hiểu sâu sắc cách hoạt động của các hệ thống AI tự quyết (Agentic Workflows), cơ chế tự động gọi công cụ (**Tool Calling**), kết hợp với kỹ thuật tạo câu trả lời tăng cường bằng tìm kiếm (**RAG - Retrieval-Augmented Generation**), quản lý trạng thái luồng đi (**State Management**) và tối ưu hóa chi phí token.

---

## 1. Giới thiệu tổng quan

Dự án này ứng dụng mô hình lập trình dạng đồ thị hướng đối tượng (Graph-based Programming) của **LangGraph** để xây dựng các agent thông minh. Trong đó, cốt lõi là một **RAG Agent** có khả năng tự động truy xuất dữ liệu từ các tài liệu PDF lớn:

1. **Nhận câu hỏi**: Agent tiếp nhận đầu vào của người dùng.
2. **Suy luận & Quyết định**: Sử dụng mô hình ngôn ngữ lớn (LLM - Gemini) để phân tích xem có cần gọi công cụ bổ trợ tìm kiếm thông tin hay không.
3. **Thực thi Công cụ (Tool Execution)**: Tự động chạy truy vấn tìm kiếm dữ liệu (Retriever) trên cơ sở dữ liệu vector (**ChromaDB**).
4. **Nhận phản hồi**: Đưa dữ liệu thô tìm được từ tài liệu ngược trở lại ngữ cảnh của LLM dưới dạng tin nhắn công cụ (**ToolMessage**).
5. **Tổng hợp**: LLM đọc hiểu ngữ cảnh tài liệu và đưa ra câu trả lời chính xác nhất kèm trích dẫn nguồn, hạn chế tối đa hiện tượng ảo tưởng (hallucination).

Dự án cũng bao gồm các mẫu Agent thực hành khác như:
*   **Simple Agent** (`AgentBot.py`): Mô hình hội thoại cơ bản.
*   **Memory Agent** (`MemoryAgent.py`): Hội thoại có lưu trữ lịch sử và ghi nhật ký (`logging.txt`).
*   **ReAct Agent** (`React.py`): Khung lập luận - Hành động (Reasoning & Acting) sử dụng các công cụ toán học cơ bản.
*   **Drafter Agent** (`Drafter.py`): Trợ lý soạn thảo văn bản có khả năng chỉnh sửa và lưu tệp tự động.

---

## 2. LangGraph là gì?

Thông thường, khi xây dựng ứng dụng với LLM, chúng ta thường đi theo các chuỗi tuyến tính (Sequential Chains) cố định: đầu ra bước A là đầu vào bước B. Tuy nhiên, các AI Agent thực tế đòi hỏi cấu trúc phức tạp hơn: có vòng lặp, có rẽ nhánh dựa trên điều kiện, và có khả năng thử lại nếu thất bại.

**LangGraph** là thư viện mở rộng của LangChain được thiết kế riêng để giải quyết bài toán này bằng cách biểu diễn luồng hoạt động dưới dạng một đồ thị (**Graph**):

*   **Node (Nút)**: Đại diện cho các bước tính toán hoặc xử lý (ví dụ: nút gọi LLM, nút thực thi mã Python, nút gọi database).
*   **Edge (Cạnh)**: Đường liên kết xác định thứ tự chuyển dịch giữa các node.
*   **State (Trạng thái)**: Cấu trúc dữ liệu chung được truyền qua lại và cập nhật liên tục bởi các node trong suốt chu kỳ chạy đồ thị.
*   **Conditional Edge (Cạnh có điều kiện)**: Cho phép đồ thị rẽ nhánh động dựa trên logic lập luận của LLM hoặc kết quả từ bước trước (ví dụ: chuyển sang chạy công cụ nếu LLM yêu cầu, hoặc kết thúc nếu câu trả lời đã hoàn chỉnh).

> [!NOTE]
> Khác với chuỗi tuyến tính, LangGraph cho phép tạo các luồng có tính tuần hoàn (vòng lặp) một cách tự nhiên và an toàn, rất lý tưởng để tạo ra các tác vụ tự sửa lỗi (Self-Correction) hoặc tương tác đa bước.

---

## 3. Kiến trúc tổng thể của Project

Dưới đây là quy trình xử lý dữ liệu và luồng chạy đồ thị khi người dùng đặt câu hỏi cho **RAG Agent**:

### Luồng Chuẩn bị Dữ liệu (Offline / Ingestion Pipeline)
```
[Tài liệu PDF] -> [PyPDFLoader] -> [Tách nhỏ - RecursiveCharacterTextSplitter] 
      -> [GoogleGenerativeAIEmbeddings] -> [Lưu trữ vào ChromaDB] -> [Retriever Tool]
```

### Luồng Thực thi Đồ thị (Online / Agent Loop)

```mermaid
flowchart TD
    A[User Question] --> B[LLM Node]
    B --> C{Need Tool?}
    C -- Yes --> D[Retriever Tool]
    D --> E[Search Chroma Vector DB]
    E --> F[Return Relevant Chunks]
    F --> B
    C -- No --> G[Final Answer]
```

---

## 4. Giải thích chi tiết mã nguồn

Dưới đây là vai trò chi tiết của từng thành phần quan trọng xuất hiện trong code của dự án:

| Thành phần | Vai trò & Ý nghĩa | Vị trí trong Pipeline |
| :--- | :--- | :--- |
| `load_dotenv()` | Tải các biến môi trường từ tệp `.env` (như API Key) vào hệ thống bảo mật, tránh lộ lọt thông tin. | Khởi tạo ban đầu |
| `ChatGoogleGenerativeAI` | Khai báo và cấu hình kết nối tới mô hình ngôn ngữ lớn **Gemini** (ví dụ: `gemini-2.5-flash`). | Bộ não xử lý của Agent |
| `GoogleGenerativeAIEmbeddings` | Biến đổi văn bản tự nhiên thành các chuỗi vector số học mang ý nghĩa ngữ nghĩa. | Nạp dữ liệu & Tìm kiếm |
| `PyPDFLoader` | Đọc nội dung thô từ tệp PDF của dự án. | Chuẩn bị dữ liệu (Ingestion) |
| `RecursiveCharacterTextSplitter` | Chia nhỏ văn bản dài thành các đoạn nhỏ hơn (chunks) có độ gối đầu để giữ ngữ cảnh liền mạch. | Chuẩn bị dữ liệu (Ingestion) |
| `Chroma` | Cơ sở dữ liệu Vector gọn nhẹ, lưu trữ dữ liệu chunk và hỗ trợ truy vấn tương đồng tốc độ cao. | Cơ sở dữ liệu |
| `retriever` | Giao diện truy vấn để tìm nhanh $k$ đoạn văn bản có độ tương đồng ngữ nghĩa cao nhất với câu hỏi. | Tìm kiếm thông tin |
| `@tool` | Decorator chuyển đổi một hàm Python thông thường thành một Công cụ (Tool) mà LLM có thể nhận diện và gọi. | Định nghĩa công cụ |
| `AgentState` | Lớp `TypedDict` định nghĩa cấu trúc dữ liệu lưu hành toàn cục trong đồ thị. | Quản lý trạng thái (State) |
| `StateGraph` | Lớp khởi tạo và quản lý cấu trúc đồ thị, liên kết các Nodes và Edges lại với nhau. | Khởi tạo cấu trúc đồ thị |
| `should_continue` | Hàm rẽ nhánh có điều kiện, kiểm tra xem LLM có sinh ra yêu cầu gọi công cụ (`tool_calls`) hay không. | Điều hướng đồ thị |
| `call_llm` | Node gọi mô hình Gemini để đưa ra quyết định hoặc phản hồi dựa trên State hiện tại. | Node thực thi |
| `take_action` | Node chịu trách nhiệm nhận thông tin cuộc gọi công cụ từ LLM, thực thi và lưu kết quả lại. | Node thực thi |
| `ToolMessage` | Tin nhắn đặc biệt chứa kết quả trả về của công cụ, gửi ngược lại cho LLM thay vì trả thẳng cho User. | Truyền nhận tin nhắn |
| `graph.add_conditional_edges` | Định nghĩa cạnh chuyển hướng động từ một node nguồn đến các node đích tùy thuộc kết quả của một hàm điều kiện. | Liên kết đồ thị |
| `graph.add_edge` | Định nghĩa cạnh chuyển hướng cố định giữa các node. | Liên kết đồ thị |
| `graph.compile` | Biên dịch toàn bộ khai báo đồ thị thành một ứng dụng chạy được (Runnable) có kiểm soát trạng thái. | Biên dịch đồ thị |

---

## 5. Giải thích State trong LangGraph

Trái tim của LangGraph chính là **AgentState**. Nó đóng vai trò như bộ nhớ chung mà tất cả các node trong đồ thị đều có quyền truy cập và cập nhật.

Trong RAG Agent, State chứa danh sách `messages` (được bổ sung dần qua decorator `add_messages` để tránh ghi đè lịch sử):

```python
class AgentState(TypedDict):
    messages: Annotated[Sequence[BaseMessage], add_messages]
```

### Các loại Tin nhắn (Message Types) trong Đồ thị:

*   **`SystemMessage`**: Lời nhắc chỉ thị hệ thống (System Prompt) giúp định hình tính cách, phạm vi kiến thức, và quy tắc ứng xử của Agent.
*   **`HumanMessage`**: Câu hỏi hoặc phản hồi đầu vào trực tiếp từ người dùng.
*   **`AIMessage`**: Phản hồi được sinh ra từ mô hình LLM. Phản hồi này có thể chứa văn bản trả lời hoặc yêu cầu gọi công cụ (`tool_calls`).
*   **`ToolMessage`**: Chứa kết quả thô sau khi chạy các công cụ (như truy xuất database). Tin nhắn này đóng vai trò cung cấp bằng chứng ngữ cảnh để LLM đọc và tổng hợp, **không hiển thị trực tiếp lên giao diện người dùng**.

---

## 6. Cơ chế Tool Calling (Gọi công cụ)

Một hiểu lầm phổ biến là LLM tự chạy code Python hoặc tự truy vấn cơ sở dữ liệu. Thực tế, **LLM không trực tiếp chạy tool**. Quy trình diễn ra như sau:

1. LLM nhận câu hỏi và nhận diện các mô tả công cụ được gắn kèm (`bind_tools`).
2. LLM nhận ra nó cần thông tin từ tài liệu và sinh ra một định dạng JSON mô tả việc gọi tool (gồm tên tool và tham số đầu vào, ví dụ: `retriever_tool(query='Stock market trends')`).
3. Đồ thị chuyển trạng thái sang node thực thi (`take_action`). Node này sẽ chạy code Python thực tế để đọc ChromaDB.
4. Kết quả từ database được bọc vào `ToolMessage` kèm `tool_call_id` tương ứng và ghi lại vào State.
5. Đồ thị quay ngược lại node LLM để LLM đọc dữ liệu mới nhận và trả lời người dùng.

```mermaid
sequenceDiagram
    participant User
    participant LLM
    participant Tool
    participant VectorDB

    User->>LLM: Hỏi câu hỏi (HumanMessage)
    Note over LLM: Nhận diện cần công cụ
    LLM->>Tool: Yêu cầu gọi công cụ (tool_calls)
    Tool->>VectorDB: Thực hiện tìm kiếm ngữ nghĩa
    VectorDB-->>Tool: Trả về các đoạn tài liệu tương thích
    Tool-->>LLM: Trả kết quả dưới dạng ToolMessage
    Note over LLM: Đọc kết quả & Tổng hợp câu trả lời
    LLM-->>User: Trả lời hoàn chỉnh (AIMessage)
```

---

## 7. Tìm hiểu RAG (Retrieval-Augmented Generation)

Khi xử lý các tài liệu lớn (như tệp PDF báo cáo tài chính dài hàng trăm trang), chúng ta gặp 2 trở ngại lớn: giới hạn ngữ cảnh của LLM (Context Window) và chi phí token rất đắt đỏ. 

Giải pháp là **RAG**:
*   **Chunking**: Văn bản PDF được cắt nhỏ bằng `RecursiveCharacterTextSplitter` thành các đoạn 1000 ký tự, gối nhau 200 ký tự để không mất ý.
*   **Embeddings**: Dùng model `gemini-embedding-001` biến các đoạn này thành vector 768 chiều đại diện cho ý nghĩa của chúng.
*   **Retrieval**: Khi người dùng hỏi, hệ thống so sánh khoảng cách vector để tìm ra $k = 5$ đoạn văn bản liên quan nhất và gửi kèm vào prompt.

### Ưu điểm vượt trội:
*   **Giảm thiểu Hallucination**: AI trả lời dựa trên dữ liệu thực tế thay vì tự suy đoán.
*   **Tiết kiệm chi phí**: Thay vì gửi 100 trang PDF, chúng ta chỉ gửi 5 đoạn phù hợp nhất (khoảng 3-5KB văn bản).

---

## 8. Vấn đề Token và Phình to Tin nhắn (Message Swelling)

Khi một Agent hoạt động qua nhiều lượt hỏi đáp, danh sách `messages` trong State sẽ tăng trưởng theo cấp số nhân. Đặc biệt, mỗi lần gọi `retriever_tool` sẽ chèn các `ToolMessage` chứa lượng lớn dữ liệu thô từ tài liệu PDF vào lịch sử chat. Điều này làm tăng độ trễ và đẩy chi phí API lên cao.

### Giải pháp tối ưu (Best Practices):
1.  **Lọc lịch sử tin nhắn**: Chỉ lưu trữ các cặp `HumanMessage` và `AIMessage` chính thức vào lịch sử lâu dài, lược bỏ hoặc nén các `ToolMessage` sau khi đồ thị kếtthuốc lượt chạy.
2.  **Giới hạn cửa sổ tin nhắn**: Sử dụng cơ chế cắt bớt lịch sử (chỉ giữ lại $N$ tin nhắn gần nhất) trước khi gửi cho LLM.
3.  **Tách biệt bộ nhớ ngắn hạn và dài hạn**: Lưu các dữ liệu trung gian vào bộ nhớ tạm thời của lượt chạy (Short-term memory) và lưu tóm tắt ý chính của cuộc hội thoại vào bộ nhớ dài hạn (Long-term memory).

---

## 9. Cấu trúc thư mục dự án và Chi tiết các tệp tin

### Sơ đồ thư mục

```
LangGraph-from-Scratch/
│
├── Agent/                          # Chứa các Agent Python chạy bằng terminal
│   ├── AgentBot.py                 # Bot hội thoại đơn giản không bộ nhớ
│   ├── MemoryAgent.py              # Bot hội thoại có lưu lịch sử và ghi log
│   ├── React.py                    # Bot lập luận và gọi công cụ (ReAct)
│   ├── Drafter.py                  # Bot trợ lý viết và lưu file tài liệu tự động
│   ├── RAG_Agent.py                # Core RAG Agent tích hợp ChromaDB & PDF
│   └── Stock_Market_Performance_2024.pdf  # Tài liệu PDF dùng cho truy vấn RAG
│
├── Exercises/                      # Các bài tập thực hành đồ thị LangGraph (.ipynb)
│   ├── 1.ipynb
│   ├── 2.ipynb
│   ├── 3.ipynb
│   ├── 4.ipynb
│   └── 5.ipynb
│
├── Graphs/                         # Các ví dụ cấu trúc đồ thị cơ bản (.ipynb)
│   ├── Hello_World_Graph.ipynb
│   ├── Sequential_Graph.ipynb
│   ├── Conditional_graph.ipynb
│   ├── Looping_Graph.ipynb
│   └── Multiple_inputs.ipynb
│
├── .gitignore                      # Chỉ định các tệp/thư mục Git bỏ qua
├── requirements.txt                # Danh sách các thư viện cần cài đặt
├── .env.example                    # Tệp cấu hình mẫu API Key
└── README.md                       # Tài liệu hướng dẫn sử dụng dự án
```

### Chi tiết các tệp tin trong các thư mục chính

#### 1. Thư mục `Agent/` (Các mô hình AI Agent chạy bằng Python script)
*   **`AgentBot.py`**:
    *   *Mục đích*: Điểm bắt đầu cơ bản nhất để kiểm tra kết nối với Gemini API.
    *   *Chi tiết kỹ thuật*: Xây dựng một đồ thị đơn giản nhất gồm một Node duy nhất (`process`) để gọi mô hình Gemini 2.5 Flash. Dự án này chạy một luồng hội thoại không lưu trạng thái (Stateless), tức là mỗi câu hỏi gửi lên sẽ độc lập với câu hỏi trước.
*   **`MemoryAgent.py`**:
    *   *Mục đích*: Tích hợp bộ nhớ hội thoại ngắn hạn vào Agent.
    *   *Chi tiết kỹ thuật*: Thay vì khởi tạo lại State mỗi lượt, tệp này duy trì danh sách lịch sử tin nhắn (`conversation_history`) giữa các vòng lặp. Khi người dùng nhập `exit`, chương trình sẽ tự động định dạng và lưu toàn bộ cuộc hội thoại của bạn vào một file nhật ký cục bộ có tên `logging.txt`.
*   **`React.py`**:
    *   *Mục đích*: Minh họa mô hình lập luận ReAct (Reasoning and Acting) kết hợp sử dụng công cụ.
    *   *Chi tiết kỹ thuật*: Agent được cấp 3 công cụ toán học tự tạo (`add`, `subtract`, `multiply`). Khi người dùng đưa ra các câu hỏi toán học phức tạp cần tính toán đa bước (ví dụ: *"Cộng 40 với 12 sau đó nhân với 6 rồi trừ đi 10"*), LLM sẽ quyết định gọi tuần tự các công cụ thích hợp để tìm ra kết quả chính xác, thay vì tự tính nhẩm (giúp tránh lỗi tính toán sai của LLM).
*   **`Drafter.py`**:
    *   *Mục đích*: Một trợ lý ảo giúp soạn thảo, sửa đổi văn bản và tự động xuất bản file tài liệu.
    *   *Chi tiết kỹ thuật*: Sở hữu 2 công cụ là `update` (để viết hoặc cập nhật toàn bộ nội dung của một tài liệu lưu trữ toàn cục) và `save` (để ghi nội dung tài liệu ra một file `.txt` cụ thể trên ổ cứng). Agent sẽ lặp lại quá trình lắng nghe yêu cầu chỉnh sửa của người dùng cho đến khi nhận được chỉ thị lưu file và kết thúc luồng chạy.
*   **`RAG_Agent.py`**:
    *   *Mục đích*: Agent cốt lõi kết hợp truy xuất tài liệu bên ngoài (RAG) và đồ thị điều hướng LangGraph.
    *   *Chi tiết kỹ thuật*: Nạp tệp PDF Báo cáo hiệu suất thị trường chứng khoán 2024, chia nhỏ văn bản và lưu trữ vector hóa vào cơ sở dữ liệu `ChromaDB`. Agent được trang bị công cụ tìm kiếm ngữ nghĩa `retriever_tool` để đọc dữ liệu từ vector store. Đồ thị sẽ tự động rẽ nhánh dựa trên hàm điều kiện `should_continue` để gọi công cụ tìm kiếm dữ liệu nếu câu hỏi của người dùng nằm trong tài liệu PDF.

#### 2. Thư mục `Graphs/` (Các bài thực hành đồ thị căn bản)
*   **`Hello_World_Graph.ipynb`**: Bài thực hành đầu tiên để khởi tạo một đồ thị rỗng, định nghĩa một State đơn giản, thêm các Node cơ bản và chạy đồ thị bằng lệnh `.invoke()`.
*   **`Sequential_Graph.ipynb`**: Thực hành thiết kế luồng đồ thị tuyến tính (Sequential Workflows) chạy tuần tự từ Node A sang Node B sang Node C.
*   **`Conditional_graph.ipynb`**: Cách sử dụng các Cạnh có điều kiện (`add_conditional_edges`) để định tuyến Agent đi theo các hướng khác nhau dựa trên kết quả đầu ra của Node trước đó.
*   **`Looping_Graph.ipynb`**: Thực hành thiết kế các liên kết tuần hoàn (vòng lặp) cho phép Agent quay lại Node cũ để thử lại hoặc cập nhật dữ liệu.
*   **`Multiple_inputs.ipynb`**: Bài học về cách xử lý luồng trạng thái phức tạp khi có nhiều nguồn dữ liệu đầu vào khác nhau cùng đổ về một Node.

#### 3. Thư mục `Exercises/` (Các bài tập củng cố kiến thức)
*   **`1.ipynb` (Khởi đầu với Đồ thị Đơn giản)**:
    *   *Mục tiêu*: Bài tập thực hành làm quen cách khai báo và gọi một đồ thị LangGraph tối giản.
    *   *Nội dung*: Định nghĩa một `AgentState` cơ bản kiểu `TypedDict` chứa thuộc tính `message` dạng chuỗi. Thêm một Node duy nhất thực hiện việc cộng thêm chuỗi thông báo chúc mừng người học và thực thi chạy đồ thị thông qua câu lệnh `app.invoke()`.
*   **`2.ipynb` (Xử lý Tính toán với State)**:
    *   *Mục tiêu*: Làm quen với việc quản lý các thuộc tính số học và phép toán động trong `AgentState`.
    *   *Nội dung*: State chứa danh sách các số nguyên (`values`), tên người dùng (`name`), phép toán lựa chọn (`operation`), và chuỗi kết quả (`result`). Thực hành xử lý tính toán tổng hoặc tích của chuỗi số dựa trên phép toán truyền vào trong State.
*   **`3.ipynb` (Chuỗi Đồ thị Tuyến tính - Sequential Flow)**:
    *   *Mục tiêu*: Xây dựng và kết nối đồ thị có luồng xử lý dữ liệu qua nhiều node liên tiếp.
    *   *Nội dung*: Xây dựng chuỗi 3 nodes liên tiếp (`first_node` -> `second_node` -> `third_node`) để lần lượt xử lý các thông tin cá nhân của người dùng (tên, tuổi, kỹ năng) và cập nhật ghép nối chuỗi hoàn chỉnh vào trường `result` của State.
*   **`4.ipynb` (Đồ thị Rẽ nhánh có Điều kiện - Conditional Flow)**:
    *   *Mục tiêu*: Thiết lập logic rẽ nhánh động của đồ thị dựa trên điều kiện của dữ liệu đầu vào.
    *   *Nội dung*: Xây dựng một máy tính đa bước nhận đầu vào gồm các cặp số và phép tính. Sử dụng các node tính toán cộng, trừ, nhân, chia cùng các hàm điều hướng rẽ nhánh (`decision1`, `decision2`) để quyết định node tiếp theo nào sẽ được chạy dựa trên phép toán được yêu cầu.
*   **`5.ipynb` (Game Tự động Đoán Số - Higher or Lower Game - Looping Flow)**:
    *   *Mục tiêu*: Thực hành xây dựng đồ thị có liên kết tuần hoàn (vòng lặp) để giải quyết một bài toán tương tác liên tục.
    *   *Nội dung*: Phát triển một game đoán số tự động giữa hai giới hạn trên và dưới. `AgentState` theo dõi các thông số như số mục tiêu cần đoán (`target_number`), lịch sử đoán (`guesses`), số lần đoán (`attempts`), gợi ý (`hint`), giới hạn trên/dưới. Đồ thị sẽ lặp đi lặp lại các bước đoán số và kiểm tra, tự động thu hẹp phạm vi đoán dựa trên gợi ý từ hệ thống cho đến khi tìm ra đáp án chính xác.


---

## 10. Hướng dẫn cài đặt và sử dụng

### Bước 1: Clone kho lưu trữ
```bash
git clone https://github.com/caoban123/LangGraph-from-Scratch.git
cd LangGraph-from-Scratch
```

### Bước 2: Tạo và kích hoạt môi trường ảo
*   **Trên Windows:**
    ```bash
    python -m venv .venv
    .venv\Scripts\activate
    ```
*   **Trên macOS/Linux:**
    ```bash
    python -m venv .venv
    source .venv/bin/activate
    ```

### Bước 3: Cài đặt các thư viện cần thiết
```bash
pip install -r requirements.txt
```

### Bước 4: Thiết lập biến môi trường
Tạo một tệp tin `.env` nằm trong thư mục `Agent/` (hoặc thư mục gốc tùy cấu hình chạy) dựa theo mẫu của `.env.example`:
```env
GOOGLE_API_KEY=your_gemini_api_key_here
```

---

## 11. Hướng dẫn chạy dự án

Để chạy thử nghiệm **RAG Agent**, di chuyển vào thư mục `Agent` và thực thi:
```bash
cd Agent
python RAG_Agent.py
```

### Minh họa Output khi chạy thành công:
```text
PDF has been loaded and has 12 pages
Created ChromaDB vector store!

=== RAG AGENT ===

What is your question: What were the main stock market trends in 2024?

Calling Tool: retriever_tool with query: main stock market trends 2024
Result length: 3420
Tools Execution Complete. Back to the model!

=== ANSWER ===
Dựa vào tài liệu "Stock Market Performance 2024", các xu hướng chính bao gồm:
1. Nhóm ngành công nghệ thông tin tiếp tục dẫn đầu thị trường nhờ làn sóng phát triển AI (Trang 3).
2. Sự biến động mạnh của lãi suất từ Cục Dự trữ Liên bang Mỹ (Fed) ảnh hưởng lớn đến tâm lý nhà đầu tư (Trang 5).
...
```

---

## 12. Các lỗi thường gặp và cách sửa

1.  **Lỗi: `ModuleNotFoundError: No module named 'langchain.text_splitter'`**
    *   *Nguyên nhân*: Do các phiên bản mới của LangChain đã tách module text splitter ra một package độc lập.
    *   *Cách sửa*: Đổi dòng import trong code thành:
        ```python
        from langchain_text_splitters import RecursiveCharacterTextSplitter
        ```
2.  **Lỗi: `FileNotFoundError: PDF file not found: Stock_Market_Performance_2024.pdf`**
    *   *Cách sửa*: Đảm bảo bạn chạy lệnh `python RAG_Agent.py` khi đang đứng đúng ở thư mục chứa tệp tin PDF này (thư mục `Agent/`).
3.  **Lỗi: Trùng lặp dữ liệu trong Vector DB khi chạy lại nhiều lần**
    *   *Cách sửa*: Trong file `RAG_Agent.py`, hiện tại mỗi lần khởi động code sẽ nạp lại PDF vào ChromaDB. Ở môi trường production, hãy tách biệt phần **Indexing** (chạy một lần để nạp dữ liệu vào database) và phần **Querying** (chỉ gọi `Chroma` ở chế độ đọc).

---

## 13. Định hướng cải tiến trong tương lai

*   [ ] **Sử dụng ToolNode mặc định**: Thay thế hàm tự viết `take_action` bằng thư viện chuẩn `from langgraph.prebuilt import ToolNode` để tăng độ ổn định và giảm lượng code dư thừa.
*   [ ] **Tích hợp Reranking**: Sử dụng mô hình Cohere Rerank để sắp xếp lại độ ưu tiên của các văn bản được truy xuất trước khi đưa vào LLM.
*   [ ] **Thêm Giao diện người dùng**: Xây dựng UI trực quan bằng **Streamlit** hoặc kết nối API thông qua **FastAPI**.
*   [ ] **Tối ưu bộ nhớ**: Áp dụng cơ chế lưu trữ checkpoint của LangGraph (`MemorySaver`) để lưu trạng thái phiên chat của nhiều người dùng khác nhau.

---

## 14. Ghi chú học tập (Learning Takeaways)

Qua dự án này, bản thân người học đã tiếp thu và làm chủ các kiến thức sau:
*   Cách tư duy luồng xử lý AI dưới dạng Đồ thị đồ sộ nhưng chặt chẽ.
*   Hiểu rõ vòng đời của một Tool Call và cách LLM tương tác với môi trường bên ngoài.
*   Kỹ năng xử lý dữ liệu RAG cơ bản, hiểu cấu trúc của cơ sở dữ liệu Vector.
*   Ý thức về việc quản lý và tối ưu hóa số lượng token truyền tải qua mạng.

---

## Credits / References

*   **Video học tập gốc**: [YouTube - LangGraph Complete Course](https://www.youtube.com/watch?v=jGg_1h0qzaM&t=1995s)
*   **Tài liệu tham khảo chính**:
    *   [LangGraph Documentation](https://langchain-ai.github.io/langgraph/)
    *   [LangChain Documentation](https://python.langchain.com/)
    *   [Google Gemini API Docs](https://ai.google.dev/)
