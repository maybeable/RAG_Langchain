跑测试

先进入虚拟环境下，用 pytest：

bash

pytest test/ -q
在项目根目录（D:/code/RAG_Langchain）下执行就行。全程约 45 秒，末尾显示 47 passed 即全绿。

其他常用：

bash

pytest test/ -v                                        # 显示每个用例名
pytest test/test_splitter.py -q                        # 只跑一个文件
pytest test/test_splitter.py::test_python_indentation_preserved -q   # 只跑一个用例
pytest test/ -k id -q                                  # 按名字筛选
pytest test/ -x                                        # 第一个失败就停
pytest test/ -x -s                                     # 失败时显示 print 输出

测试用 tmp_path 临时向量库，不会碰 chroma_db