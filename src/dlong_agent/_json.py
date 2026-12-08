"""提供供模式解析方共享的 JSON 解析辅助函数。"""
def unique_object(pairs):
    """将键值对构造成对象，并拒绝重复的 JSON 键。"""
    value = {}
    for key, item in pairs:
        if key in value:
            raise ValueError("duplicate JSON key")
        value[key] = item
    return value
