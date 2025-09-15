from pprint import pprint
from sglang.srt.managers.schedule_batch import Req
from collections import defaultdict

class VTCHandler:
    def __init__(self, fair_weights=defaultdict(lambda: 1), input_price=1, output_price=2):
        self.counters = {}
        self.input_price = input_price
        self.output_price = output_price
        self.last_user = None
        self.fair_weights = fair_weights

    def get_user_requests(self, waiting_queue: list[Req], user_id: str) -> list[Req]:
        return [req for req in waiting_queue if req.user_id == user_id]

    def client_is_backlogged(self, waiting_queue: list[Req], new_request: Req) -> bool:
        return len(self.get_user_requests(waiting_queue, new_request.user_id)) > 0

    def check_counter_lift(self, waiting_queue: list[Req], request: Req) -> None:
        # print("-----")
        # print("check counter lift")
        # print("request:")
        # pprint(request)
        # print("-----")
        user = request.user_id
        if user not in self.counters:
            self.counters[user] = 0

        if not self.client_is_backlogged(waiting_queue, request):
            if len(waiting_queue) == 0:                
                self.counters[user] = max(
                    self.counters[user], (
                        self.counters[self.last_user] if self.last_user else 0
                    )
                )
            else:
                self.counters[user] = max(min(self.counters[client] for client in set(req.user_id for req in waiting_queue)), self.counters[user])
 
    def update_counter_for_output_tokens(self, batch: list[Req]
    ):
        # batch.group_by { |request| request.client }.each { |client, requests| client.counter += w_q * requests.length } 
        for request in batch.reqs:
            if request.user_id not in self.counters:
                self.counters[request.user_id] = 0
            self.counters[request.user_id] += self.output_price * 1
            self.last_user = request.user_id

        # print("-----")
        # print("output")
        # print("counters:")
        # pprint(self.counters)
        # print(f"last user: {self.last_user}")
        # print("-----")


    def get_incremented_count_due_to_input(self, req: Req) -> float:
        return self.input_price * len(req.origin_input_ids) / self.fair_weights[req.user_id]

    def increment_counter_by_input(self, active_counters: dict[str, float], req: Req):
        count_to_be_added = self.get_incremented_count_due_to_input(req)
        self.counters[req.user_id] += count_to_be_added
        active_counters[req.user_id] += count_to_be_added

        # print("-----")
        # print("input")
        # print("counters:")
        # pprint(self.counters)
        # print("-----")

        return (active_counters, self.counters)