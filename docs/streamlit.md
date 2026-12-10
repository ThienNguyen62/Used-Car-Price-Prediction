sử dụng streamlit
trình duyệt -> streamlit ( giao diện + logic python) -> ml mobdel

python -m streamlit run app.py

3. Streamlit có thể làm được những gì?
Chức năng	Cú pháp
Hiển thị tiêu đề	st.title()
Hiển thị văn bản	st.write()
Nhập văn bản	st.text_input()
Nhập số	st.number_input()
Danh sách lựa chọn	st.selectbox()
Nút bấm	st.button()
Thanh trượt	st.slider()
Tải file lên	st.file_uploader()
Hiển thị bảng dữ liệu	st.dataframe()
Hiển thị biểu đồ	st.line_chart()
Hiển thị ảnh	st.image()
Hiển thị chỉ số thống kê	st.metric()
Thanh điều hướng bên trái	st.sidebar

hoạt động theo kiến trúc client-server của ứng dụng web
tiền xử lý dữ liệu -> ml model -> kết quả

Khi người dùng tương tác với widget, mặc định Streamlit sẽ chạy lại script Python từ trên xuống dưới để cập nhật giao diện. Nó cũng cung cấp cơ chế quản lý trạng thái và bộ nhớ đệm để tránh tính toán không cần thiết.

Streamlit tự đảm nhiệm nhiều công việc liên quan đến giao diện và giao tiếp giữa trình duyệt với server.

chạy
 python -m streamlit hello
 enter
 