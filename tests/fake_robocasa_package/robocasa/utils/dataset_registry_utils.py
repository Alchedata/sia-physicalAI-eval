def get_task_horizon(task):
    return {"KettleBoiling": 60}.get(task, 40)
