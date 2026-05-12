# Evaluation Report - 2026-05-12

## Summary Metrics

| Metric | Value |
|---|---|
| Exact Match (norm) | 0.0000 |
| ROUGE-L | 0.3356 |
| SacreBLEU | 20.3952 |
| BERTScore F1 | 0.9029 |
| Placeholder Score | 0.6242 |
| #Samples | 298 |

## Placeholder Breakdown

```
# Placeholder Precision/Recall by (intent, category)
('delivery_period', 'DELIVERY'): P=0.909 R=1.000 F1=0.952 (n=11)
('payment_issue', 'PAYMENT'): P=0.000 R=0.000 F1=0.000 (n=10)
('track_order', 'ORDER'): P=0.733 R=0.846 F1=0.786 (n=11)
('check_refund_policy', 'REFUND'): P=0.000 R=0.000 F1=0.000 (n=11)
('create_account', 'ACCOUNT'): P=0.333 R=0.800 F1=0.471 (n=11)
('track_refund', 'REFUND'): P=0.364 R=0.889 F1=0.516 (n=11)
('newsletter_subscription', 'SUBSCRIPTION'): P=0.000 R=0.000 F1=0.000 (n=11)
('delivery_options', 'DELIVERY'): P=0.667 R=0.714 F1=0.690 (n=11)
('delete_account', 'ACCOUNT'): P=0.571 R=1.000 F1=0.727 (n=11)
('contact_customer_service', 'CONTACT'): P=0.333 R=0.786 F1=0.468 (n=11)
('cancel_order', 'ORDER'): P=0.931 R=0.985 F1=0.957 (n=12)
('place_order', 'ORDER'): P=0.000 R=0.000 F1=0.000 (n=11)
('recover_password', 'ACCOUNT'): P=0.364 R=0.211 F1=0.267 (n=11)
('switch_account', 'ACCOUNT'): P=0.576 R=0.974 F1=0.724 (n=11)
('check_invoice', 'INVOICE'): P=0.455 R=0.682 F1=0.545 (n=11)
('contact_human_agent', 'CONTACT'): P=1.000 R=1.000 F1=1.000 (n=10)
('change_order', 'ORDER'): P=1.000 R=1.000 F1=1.000 (n=12)
('review', 'FEEDBACK'): P=1.000 R=1.000 F1=1.000 (n=11)
('get_refund', 'REFUND'): P=1.000 R=0.400 F1=0.571 (n=11)
('registration_problems', 'ACCOUNT'): P=0.000 R=0.000 F1=0.000 (n=11)
('complaint', 'FEEDBACK'): P=0.000 R=0.000 F1=0.000 (n=11)
('get_invoice', 'INVOICE'): P=0.333 R=0.529 F1=0.409 (n=11)
('change_shipping_address', 'SHIPPING'): P=1.000 R=1.000 F1=1.000 (n=12)
('check_cancellation_fee', 'CANCEL'): P=1.000 R=1.000 F1=1.000 (n=11)
('check_payment_methods', 'PAYMENT'): P=1.000 R=1.000 F1=1.000 (n=11)
('edit_account', 'ACCOUNT'): P=0.800 R=0.500 F1=0.615 (n=11)
('set_up_shipping_address', 'SHIPPING'): P=0.000 R=0.000 F1=0.000 (n=11)

OVERALL: P=0.618 R=0.719 F1=0.665 (n=298)

TOP MISSING placeholders:
  {{Customer Support Phone Number}}: 17
  {{Website URL}}: 16
  {{Customer Support Hours}}: 13
  {{Person Name}}: 6
  {{Store Location}}: 4
  {{Online Company Portal Info}}: 3
  {{Forgot Password}}: 3
  {{Customer Support Email}}: 2
  {{Order Number}}: 2
  {{Account Category}}: 1

TOP EXTRA placeholders:
  {{Account Type}}: 16
  {{Invoice Number}}: 14
  {{Salutation}}: 11
  {{Client Last Name}}: 11
  {{Website URL}}: 10
  {{Customer Support Phone Number}}: 9
  {{Login Page URL}}: 7
  {{Account Category}}: 7
  {{Refund Amount}}: 7
  {{Currency Symbol}}: 7
```
